@echo off
setlocal EnableExtensions

set "BIPOD_DIR=%~dp0"
set "BIPOD_SELF=%~f0"
set "BIPOD_LOG_DIR=%BIPOD_DIR%logs"
if not exist "%BIPOD_LOG_DIR%" mkdir "%BIPOD_LOG_DIR%"

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$raw = [IO.File]::ReadAllText($env:BIPOD_SELF); $idx = $raw.LastIndexOf([Environment]::NewLine + '###PS_START###'); if ($idx -lt 0) { $idx = $raw.LastIndexOf(\"`n###PS_START###\") }; Invoke-Expression $raw.Substring($raw.IndexOf(\"`n\", $idx + 1) + 1)"
exit /b %errorlevel%

###PS_START###
$ErrorActionPreference = 'Stop'

$dir = $env:BIPOD_DIR
$logDir = $env:BIPOD_LOG_DIR
$configPath = Join-Path $dir 'config.yaml'

$explicitVenv = $null
$backendSetting = $null
$modelSetting = $null
$tzSetting = 'Pacific/Auckland'

if (Test-Path $configPath) {
    foreach ($line in [IO.File]::ReadAllLines($configPath)) {
        if ($line -match '^\s*#') { continue }
        if ($line -match '^\s*(?:venv|virtual_env|venv_path)\s*:\s*(.+?)\s*$') {
            $val = ($matches[1] -replace '\s+#.*$', '').Trim().Trim('"').Trim("'")
            if ($val) { $explicitVenv = $val }
        } elseif ($line -match '^\s*backend\s*:\s*(.+?)\s*$') {
            $val = ($matches[1] -replace '\s+#.*$', '').Trim().Trim('"').Trim("'")
            if ($val) { $backendSetting = $val.ToLowerInvariant() }
        } elseif ($line -match '^\s*model\s*:\s*(.+?)\s*$') {
            $val = ($matches[1] -replace '\s+#.*$', '').Trim().Trim('"').Trim("'")
            if ($val) { $modelSetting = $val.ToLowerInvariant() }
        } elseif ($line -match '^\s*timezone\s*:\s*(.+?)\s*$') {
            $val = ($matches[1] -replace '\s+#.*$', '').Trim().Trim('"').Trim("'")
            if ($val) { $tzSetting = $val }
        }
    }
}

function Map-BackendToVenv([string]$Backend, [string]$Model) {
    switch -Regex ($Backend) {
        '^(rtx|trt|tensorrt|cuda|rfdetr)$' { return 'bipod-rtx-env' }
        '^(ov|openvino)$'                  { return 'bipod-ov-env' }
        '^(vulkan|ncnn)$'                  { return 'bipod-vulkan-env' }
    }
    if ($Model) {
        if ($Model -match '(\.trt|tensorrt|rfdetr)') { return 'bipod-rtx-env' }
        if ($Model -match 'openvino')                { return 'bipod-ov-env' }
        if ($Model -match '(ncnn|vulkan)')           { return 'bipod-vulkan-env' }
    }
    return $null
}

$venvSetting = $explicitVenv
$reason = 'config venv'

if (-not $venvSetting) {
    $mapped = Map-BackendToVenv $backendSetting $modelSetting
    if ($mapped) {
        $venvSetting = $mapped
        $reason = "backend=$backendSetting"
        if ($backendSetting -eq 'auto' -and $modelSetting) {
            $reason = "backend=auto, model=$modelSetting"
        }
    }
}

# Fallback if mapped folder doesn't exist yet (e.g. existing rfdetr-env)
$candidateList = @()
if ($venvSetting) { $candidateList += $venvSetting }
$candidateList += @('bipod-rtx-env', 'bipod-ov-env', 'bipod-vulkan-env', 'rfdetr-env')

$py = $null
$venvDir = $null
$scriptsDir = $null

foreach ($cand in ($candidateList | Select-Object -Unique)) {
    $resolved = if ([IO.Path]::IsPathRooted($cand)) { $cand } else { Join-Path $dir $cand }
    if ($resolved -match '(?i)python\.exe$') {
        $testPy = [IO.Path]::GetFullPath($resolved)
        $testScripts = Split-Path -Parent $testPy
        $testVenv = Split-Path -Parent $testScripts
    } else {
        $testVenv = [IO.Path]::GetFullPath($resolved)
        $testScripts = Join-Path $testVenv 'Scripts'
        $testPy = Join-Path $testScripts 'python.exe'
    }
    if (Test-Path $testPy) {
        $py = $testPy
        $venvDir = $testVenv
        $scriptsDir = $testScripts
        if ($cand -ne $venvSetting) { $reason = "fallback ($cand)" }
        break
    }
}

if (-not $py) {
    [Console]::Error.WriteLine("ERROR: No matching Python venv found in `"$dir`". Checked: $($candidateList -join ', ')")
    exit 1
}

$env:VIRTUAL_ENV = $venvDir
$env:PATH = "$scriptsDir;$env:PATH"
$env:TZ = $tzSetting
[Console]::WriteLine("[INIT] Using venv: $venvDir ($reason) | TZ: $tzSetting")

Add-Type -TypeDefinition @"
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

public static class BipodSupervisor {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool SetInformationJobObject(IntPtr hJob, int infoClass, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool CloseHandle(IntPtr hObject);

    [StructLayout(LayoutKind.Sequential)]
    struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct IO_COUNTERS {
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount;
        public ulong ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
        public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
        public IO_COUNTERS IoInfo;
        public UIntPtr ProcessMemoryLimit;
        public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed;
        public UIntPtr PeakJobMemoryUsed;
    }

    const int JobObjectExtendedLimitInformation = 9;
    const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000;

    static IntPtr _job = IntPtr.Zero;
    static readonly object _ioLock = new object();
    static readonly object _procLock = new object();
    static readonly List<Process> _active = new List<Process>();
    static volatile bool _stopping = false;

    public static void InitJob() {
        _job = CreateJobObject(IntPtr.Zero, null);
        var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        int size = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
        IntPtr ptr = Marshal.AllocHGlobal(size);
        try {
            Marshal.StructureToPtr(info, ptr, false);
            SetInformationJobObject(_job, JobObjectExtendedLimitInformation, ptr, (uint)size);
        } finally {
            Marshal.FreeHGlobal(ptr);
        }
    }

    static void WriteDual(string tag, string logFile, string line) {
        if (line == null) return;
        lock (_ioLock) {
            Console.WriteLine("[" + tag + "] " + line);
            File.AppendAllText(logFile, line + Environment.NewLine);
        }
    }

    public static void StartWorker(string tag, string pythonExe, string workDir, string scriptPath, string logFile, ProcessPriorityClass priority, int delaySec) {
        var t = new Thread(() => {
            while (!_stopping) {
                string ts = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
                WriteDual(tag, logFile, "[" + ts + "] Starting " + Path.GetFileName(scriptPath) + " (" + priority + " priority)...");

                Process proc = null;
                try {
                    var psi = new ProcessStartInfo {
                        FileName = pythonExe,
                        Arguments = "-u \"" + scriptPath + "\"",
                        WorkingDirectory = workDir,
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true
                    };
                    proc = new Process { StartInfo = psi };
                    proc.OutputDataReceived += (s, e) => WriteDual(tag, logFile, e.Data);
                    proc.ErrorDataReceived += (s, e) => WriteDual(tag, logFile, e.Data);
                    proc.Start();

                    if (_job != IntPtr.Zero) {
                        AssignProcessToJobObject(_job, proc.Handle);
                    }
                    try { proc.PriorityClass = priority; } catch {}

                    lock (_procLock) { _active.Add(proc); }

                    proc.BeginOutputReadLine();
                    proc.BeginErrorReadLine();
                    proc.WaitForExit();

                    lock (_procLock) { _active.Remove(proc); }

                    if (_stopping) break;

                    string endTs = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
                    WriteDual(tag, logFile, "[" + endTs + "] Exited with code " + proc.ExitCode + ". Restarting in " + delaySec + "s...");
                } catch (Exception ex) {
                    if (_stopping) break;
                    WriteDual(tag, logFile, "Supervisor error: " + ex.Message + ". Restarting in " + delaySec + "s...");
                } finally {
                    if (proc != null) proc.Dispose();
                }

                for (int i = 0; i < delaySec * 10 && !_stopping; i++) {
                    Thread.Sleep(100);
                }
            }
        });
        t.IsBackground = true;
        t.Start();
    }

    public static void Shutdown() {
        _stopping = true;
        lock (_procLock) {
            foreach (var p in _active) {
                try {
                    if (!p.HasExited) p.Kill();
                } catch {}
            }
            _active.Clear();
        }
        if (_job != IntPtr.Zero) {
            CloseHandle(_job);
            _job = IntPtr.Zero;
        }
    }
}
"@

[BipodSupervisor]::InitJob()
[BipodSupervisor]::StartWorker('LIVE', $py, $dir, (Join-Path $dir 'bipod-live.py'), (Join-Path $logDir 'bipod-live.log'), [System.Diagnostics.ProcessPriorityClass]::High, 2)
[BipodSupervisor]::StartWorker('SERVER', $py, $dir, (Join-Path $dir 'bipod-server.py'), (Join-Path $logDir 'bipod-server.log'), [System.Diagnostics.ProcessPriorityClass]::Normal, 5)

try {
    while ($true) {
        Start-Sleep -Milliseconds 250
    }
} finally {
    [BipodSupervisor]::Shutdown()
}
