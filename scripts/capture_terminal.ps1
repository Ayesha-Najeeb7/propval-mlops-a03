# Capture a real terminal window showing a command and its output as a PNG.
#   powershell -File scripts/capture_terminal.ps1 -Command "python client/test_client.py" -Out docs/screenshots/x.png
param(
    [Parameter(Mandatory = $true)][string]$Command,
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$Width = 1700,
    [int]$Height = 950,
    [int]$Cols = 104,
    [int]$Rows = 46,
    [int]$WaitSeconds = 3
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing

$src = @"
using System;
using System.Runtime.InteropServices;
public class Win {
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr hWnd, int X, int Y, int nWidth, int nHeight, bool bRepaint);
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr FindWindow(string lpClassName, string lpWindowName);
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }
}
"@
if (-not ("Win" -as [type])) { Add-Type -TypeDefinition $src }

$title = "PropVal-Evidence-" + [guid]::NewGuid().ToString("N").Substring(0, 6)
$repo = Split-Path -Parent $PSScriptRoot
$outPath = if ([System.IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $repo $Out }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outPath) | Out-Null

# Inner script: set the title, echo the command the way a prompt would, run it, hold the window open.
$inner = @"
`$host.UI.RawUI.WindowTitle = '$title'
try {
    `$b = `$host.UI.RawUI.BufferSize; `$b.Width = $Cols; `$b.Height = 3000; `$host.UI.RawUI.BufferSize = `$b
    `$w = `$host.UI.RawUI.WindowSize; `$w.Width = $Cols; `$w.Height = $Rows; `$host.UI.RawUI.WindowSize = `$w
} catch { }
Set-Location '$repo'
`$env:PYTHONPATH = '$repo'
Clear-Host
Write-Host "PS $repo> $Command" -ForegroundColor Cyan
$Command
Write-Host ""
Write-Host "PS $repo> " -NoNewline -ForegroundColor Cyan
"@

$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($inner))
# conhost (legacy console host) honours RawUI resizing, unlike Windows Terminal.
$proc = Start-Process -FilePath "$env:SystemRoot\System32\conhost.exe" `
    -ArgumentList @("powershell.exe", "-NoExit", "-NoProfile", "-EncodedCommand", $encoded) `
    -PassThru

# Wait for the titled window, then size and foreground it.
$handle = [IntPtr]::Zero
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 500
    $p = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
    if ($p -and $p.MainWindowHandle -ne 0) { $handle = $p.MainWindowHandle; break }

    # Windows Terminal hosts the console in its own process: find the window by title.
    $h = [Win]::FindWindow($null, $title)
    if ($h -ne [IntPtr]::Zero) { $handle = $h; break }
    $owner = Get-Process | Where-Object { $_.MainWindowTitle -eq $title } | Select-Object -First 1
    if ($owner) { $handle = $owner.MainWindowHandle; break }
}
if ($handle -eq [IntPtr]::Zero) { throw "Terminal window never appeared." }

[void][Win]::MoveWindow($handle, 60, 60, $Width, $Height, $true)
[void][Win]::SetForegroundWindow($handle)
Start-Sleep -Seconds $WaitSeconds

$rect = New-Object Win+RECT
[void][Win]::GetWindowRect($handle, [ref]$rect)
$w = $rect.Right - $rect.Left
$h = $rect.Bottom - $rect.Top
$bmp = New-Object System.Drawing.Bitmap($w, $h)
$gfx = [System.Drawing.Graphics]::FromImage($bmp)
$gfx.CopyFromScreen($rect.Left, $rect.Top, 0, 0, $bmp.Size)
$bmp.Save($outPath, [System.Drawing.Imaging.ImageFormat]::Png)
$gfx.Dispose(); $bmp.Dispose()

Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
Write-Host "Saved $outPath"
