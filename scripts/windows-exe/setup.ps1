# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
#
# What the Windows setup program of KISS Sorcar runs once it has unpacked
# its payload (scripts/windows-exe/installer.nsi): the payload's
# install.sh, the one installer every way of installing KISS Sorcar ends
# in, with Git Bash.
#
# A PC without Git for Windows gets it first, into the user's profile
# (%LOCALAPPDATA%\Programs\Git, where Git's own installer puts a Git for
# one user): the portable edition, which needs no administrator rights.
# KISS Sorcar itself needs that Git afterwards, for git and for the bash
# its shell tool runs commands with.
#
# install.sh's output is passed on line by line with the characters
# outside ASCII removed: the setup program's window shows them as
# garbage.  The exit status is install.sh's, 1 when it could not be run
# or did not end in time.  The setup program waits for this script, so
# every step of it has a deadline.
#
#   -GitDir DIR       where to look for, and put, the Git of the profile
#   -GitReleases URL  the releases page Git for Windows is downloaded from
#   -DownloadSeconds N  how long each request of that download may take
#   -UnpackSeconds N  how long unpacking it may take
#                     (the tests name a directory, a server and budgets
#                     of their own)

param(
    [string]$GitDir = (Join-Path $env:LOCALAPPDATA 'Programs\Git'),
    [string]$GitReleases = 'https://github.com/git-for-windows/git/releases',
    [int]$DownloadSeconds = 900,
    [int]$UnpackSeconds = 600
)

$ErrorActionPreference = 'Stop'
$Payload = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# A relative KISS_HOME is one of the directory this setup was started in;
# install.sh, started in another, gets it absolute.
if ($env:KISS_HOME) { $env:KISS_HOME = [IO.Path]::GetFullPath($env:KISS_HOME) }
$InstallMinutes = 60
# How long install.sh's output is still read once it has exited: a
# process it left running may hold the output pipe open for good.
$OutputTailSeconds = 10

function Find-GitBash {
    # The bash.exe of a Git for Windows: for all users, or in $GitDir.
    # A Git is put into $GitDir complete or not at all (Install-PortableGit).
    $roots = @($env:ProgramW6432, $env:ProgramFiles, ${env:ProgramFiles(x86)}) |
        Where-Object { $_ } | ForEach-Object { Join-Path $_ 'Git' }
    foreach ($root in @($roots) + $GitDir) {
        $bash = Join-Path $root 'bin\bash.exe'
        if (Test-Path -LiteralPath $bash -PathType Leaf) { return $bash }
    }
    return $null
}

function Get-PortableGitUrl($Client) {
    # The download of the newest portable Git for this PC.  The page of
    # the latest release redirects to its tag, v2.52.0.windows.1 or
    # v2.52.0.windows.2, whose file is PortableGit-2.52.0-64-bit.7z.exe
    # or PortableGit-2.52.0.2-64-bit.7z.exe.
    $response = $Client.GetAsync("$GitReleases/latest", [Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
    $location = $response.RequestMessage.RequestUri.AbsoluteUri
    $response.Dispose()
    if ($location -notmatch '/tag/(v(\d+\.\d+\.\d+)\.windows\.(\d+))$') {
        throw "no release tag in the answer of $GitReleases/latest ($location)"
    }
    $tag, $version, $build = $Matches[1], $Matches[2], $Matches[3]
    if ($build -ne '1') { $version = "$version.$build" }
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { '64-bit' }
    return "$GitReleases/download/$tag/PortableGit-$version-$arch.7z.exe"
}

function Install-PortableGit {
    # Download the portable Git, unpack it beside $GitDir and move it
    # there once it is whole.  The download and the unpacked tree are this
    # run's own: two setups at once do not share them, and a failed one
    # leaves neither behind.
    $run = [guid]::NewGuid().ToString('N')
    $archive = Join-Path $env:TEMP "kiss-portable-git-$run.7z.exe"
    $staging = "$GitDir.partial-$run"
    Add-Type -AssemblyName System.Net.Http
    $client = New-Object Net.Http.HttpClient
    # The whole of each request, the archive's body included.
    $client.Timeout = [TimeSpan]::FromSeconds($DownloadSeconds)
    try {
        $url = Get-PortableGitUrl $client
        Write-Output "Downloading Git for Windows from $url"
        try {
            [IO.File]::WriteAllBytes($archive, $client.GetByteArrayAsync($url).GetAwaiter().GetResult())
        } catch [Threading.Tasks.TaskCanceledException] {
            throw "the download did not finish within $DownloadSeconds seconds"
        }
        Write-Output "Unpacking Git for Windows into $GitDir"
        $info = New-Object Diagnostics.ProcessStartInfo $archive, "-o`"$staging`" -y"
        $info.UseShellExecute = $false
        $unpack = [Diagnostics.Process]::Start($info)
        if (-not $unpack.WaitForExit($UnpackSeconds * 1000)) {
            $unpack.Kill()
            $unpack.WaitForExit(10000) | Out-Null
            throw "unpacking Git for Windows took longer than $UnpackSeconds seconds"
        }
        if ($unpack.ExitCode -ne 0) { throw "unpacking Git for Windows failed (status $($unpack.ExitCode))" }
        if (-not (Test-Path -LiteralPath (Join-Path $staging 'bin\bash.exe') -PathType Leaf)) {
            throw "no bin\bash.exe in what was unpacked"
        }
        [IO.Directory]::CreateDirectory((Split-Path -Parent $GitDir)) | Out-Null
        try {
            # An empty directory in the way is removed: Directory.Delete
            # without recursion fails on a full one, which is kept, and on
            # one already gone, which leaves the way free.
            try { [IO.Directory]::Delete($GitDir, $false) } catch { }
            [IO.Directory]::Move($staging, $GitDir)
        } catch {
            # Another setup may have put its Git there first.
            if (-not (Test-Path -LiteralPath (Join-Path $GitDir 'bin\bash.exe') -PathType Leaf)) {
                throw "$GitDir is in the way of the Git unpacked; remove it and run this setup again"
            }
        }
    } finally {
        $client.Dispose()
        Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $staging) { Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

function Read-ServiceRecord([string]$File) {
    # The text of the daemon's record $File, $null when there is none.
    # While an install replaces it (kiss.core.utils.atomic_write_text,
    # whose staged copy .kiss-web-service.json-<hex> stands beside it)
    # Windows opens it for no one or not at all for a moment: that is
    # waited out, as kiss.server.windows_install.service_workdir does.
    $deadline = [DateTime]::UtcNow.AddSeconds(2)
    while ($true) {
        try { return [IO.File]::ReadAllText($File) } catch { }
        $staged = Get-ChildItem -LiteralPath (Split-Path -Parent $File) -Force -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -like '.kiss-web-service.json-*' }
        if (-not ($staged -or (Test-Path -LiteralPath $File)) -or [DateTime]::UtcNow -gt $deadline) { return $null }
        Start-Sleep -Milliseconds 50
    }
}

function Get-WorkDir {
    # The directory the daemon serves: the one an earlier install
    # registered in the state directory install.sh restarts the daemon
    # of ($KISS_HOME, else the profile's .kiss), else the user's profile.
    $state = if ($env:KISS_HOME) { $env:KISS_HOME } else { Join-Path $env:USERPROFILE '.kiss' }
    try {
        $service = Read-ServiceRecord (Join-Path $state 'kiss-web-service.json') | ConvertFrom-Json
        if ($service.workdir -and (Test-Path -LiteralPath $service.workdir -PathType Container)) { return $service.workdir }
    } catch { }
    return $env:USERPROFILE
}

function Invoke-Installer([string]$Bash) {
    # Run install.sh with $Bash; return its exit status.
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $Bash
    # Its errors with its output, in the order they are written.  The
    # script's path reaches bash in a variable: a profile directory may
    # hold a space or a quote.
    $info.Arguments = '-c "exec bash \"$KISS_SETUP_SCRIPT\" --non-interactive 2>&1"'
    $info.EnvironmentVariables['KISS_SETUP_SCRIPT'] = ($Payload -replace '\\', '/') + '/install.sh'
    $info.WorkingDirectory = Get-WorkDir
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardInput = $true
    $info.RedirectStandardOutput = $true
    $info.StandardOutputEncoding = [Text.Encoding]::UTF8
    # The app's window opens when the install is done; the Start menu
    # folder of its shortcut need not open as well.
    $info.EnvironmentVariables['KISS_NO_REVEAL'] = '1'
    $process = [Diagnostics.Process]::Start($info)
    $process.StandardInput.Close()
    $stop = [DateTime]::UtcNow.AddMinutes($InstallMinutes)
    $exited = $false
    $read = $process.StandardOutput.ReadLineAsync()
    while ([DateTime]::UtcNow -lt $stop) {
        if ($read.Wait(500)) {
            if ($null -eq $read.Result) { break }
            [Console]::Out.WriteLine(($read.Result -replace '[^\x20-\x7E]', ''))
            $read = $process.StandardOutput.ReadLineAsync()
        }
        if (-not $exited -and $process.HasExited) {
            $exited = $true
            $tail = [DateTime]::UtcNow.AddSeconds($OutputTailSeconds)
            if ($tail -lt $stop) { $stop = $tail }
        }
    }
    # The output was left unread (a read still pending) when it did not
    # end in time: the script's exit ends that read.
    $left = [Math]::Max(0, ($stop - [DateTime]::UtcNow).TotalMilliseconds)
    if (-not $process.WaitForExit([int]$left)) {
        [Console]::Out.WriteLine("ERROR: install.sh did not finish within $InstallMinutes minutes; stopping it")
        taskkill.exe /PID $process.Id /T /F | Out-Null
        $process.WaitForExit(10000) | Out-Null
        return 1
    }
    return $process.ExitCode
}

$bash = Find-GitBash
if (-not $bash) {
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Install-PortableGit
        $bash = Find-GitBash
        if (-not $bash) { throw "no bin\bash.exe in $GitDir after unpacking" }
    } catch {
        Write-Output "ERROR: Git for Windows could not be installed: $($_.Exception.Message)"
        Write-Output 'Install it from https://gitforwindows.org and run this setup again.'
        exit 1
    }
}
Write-Output "Running install.sh with $bash"
exit (Invoke-Installer $bash)
