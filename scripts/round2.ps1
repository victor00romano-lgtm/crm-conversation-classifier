# From the PC (PowerShell): packages, sends to the instance and starts training inside tmux.
#   powershell -ExecutionPolicy Bypass -File scripts\round2.ps1 -Key C:\path\key.pem -Ip 1.2.3.4
param([Parameter(Mandatory)][string]$Key, [Parameter(Mandatory)][string]$Ip, [string]$User = "ubuntu")
$raiz = Split-Path $PSScriptRoot -Parent
wsl --cd "$raiz" bash scripts/round2_package.sh
if ($LASTEXITCODE -ne 0) { throw "Packaging failed (are all 100 reviewed?)" }
scp -i $Key "$raiz\outputs\round2.tgz" "${User}@${Ip}:~/"
if ($LASTEXITCODE -ne 0) { throw "Upload failed (key, IP or port 22)" }
ssh -i $Key "${User}@${Ip}" "mkdir -p ml-lab && tar xzf round2.tgz -C ml-lab && cd ml-lab && tmux new -d -s round2 'bash scripts/round2.sh 2>&1 | tee round2.log; exec bash'"
if ($LASTEXITCODE -ne 0) { throw "Failed to start (is there already a tmux session named round2?)" }
Write-Host ""
Write-Host "Training started. Follow it:  ssh -i $Key ${User}@${Ip} 'tail -f ml-lab/round2.log'"
Write-Host "When 'Done' shows up:        scp -i $Key ${User}@${Ip}:ml-lab/round2_results.tgz ."
Write-Host "The machine shuts down 5 min after the end. Start it again to copy the results (the public IP may change)."
