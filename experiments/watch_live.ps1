<#
Live terminal monitor for QNM-RoPE training runs.
Usage:
    powershell -ExecutionPolicy Bypass -File experiments\watch_live.ps1
#>
param(
    [string]$RunsRoot = "runs",
    [int]$IntervalSec = 5
)

while ($true) {
    Clear-Host
    Write-Host "================ QNM-RoPE Live Monitor ($(Get-Date -Format 'HH:mm:ss')) ================" -ForegroundColor Cyan
    $gpu = nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>$null
    if ($gpu) {
        Write-Host "GPU: $gpu" -ForegroundColor Green
    }

    $logs = Get-ChildItem -Path $RunsRoot -Filter "train_log.jsonl" -Recurse -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending | Select-Object -First 3

    if (-not $logs) {
        Write-Host "`nNo train_log.jsonl found under $RunsRoot yet." -ForegroundColor Yellow
    } else {
        foreach ($f in $logs) {
            $rel = $f.Directory.FullName.Replace($RunsRoot, "").TrimStart("\")
            Write-Host "`n--- Run: $rel (updated $($f.LastWriteTime.ToString('HH:mm:ss'))) ---" -ForegroundColor Yellow
            $lines = Get-Content $f.FullName -Tail 8 -ErrorAction SilentlyContinue
            foreach ($line in $lines) {
                try {
                    $obj = $line | ConvertFrom-Json
                    $valStr = if ($null -ne $obj.val_bpb) { (" | val_bpb={0:F4} val_ppl={1:F2}" -f $obj.val_bpb, $obj.val_ppl) } else { "" }
                    Write-Host ("  step {0,5:0} | tok={1,9:N0} | lr={2:E2} | loss={3:F4} | {4,7:N0} tok/s{5}" -f `
                        $obj.step, $obj.tokens, $obj.lr, $obj.train_loss, $obj.tok_per_sec, $valStr)
                } catch {
                    Write-Host "  $line"
                }
            }
        }
    }
    Write-Host "`nRefreshing every ${IntervalSec}s... (Ctrl+C to exit)" -ForegroundColor DarkGray
    Start-Sleep -Seconds $IntervalSec
}
