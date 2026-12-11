# Delete everything deploy.ps1 created (one resource group). Asks before deleting.
param([string]$ResourceGroup = "rg-dna-predictor-demo")
az group show -n $ResourceGroup -o none 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "Resource group $ResourceGroup not found"; exit 0 }
az group delete -n $ResourceGroup --no-wait   # prompts for confirmation
Write-Host "Deletion of $ResourceGroup started; it finishes in the background."
