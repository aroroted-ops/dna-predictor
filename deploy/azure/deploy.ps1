<#
Deploy the DNA predictor demonstrator to Azure Container Apps (UK South). Windows PowerShell 5.1 or PowerShell 7.

    az login
    .\deploy\azure\deploy.ps1
    .\deploy\azure\deploy.ps1 -AllowedIp 203.0.113.10      # only that IP can reach the demo

Creates, in one resource group (teardown.ps1 removes everything):
  Azure Container Registry (Basic, admin user OFF)  - image built in the cloud by ACR Tasks, no local Docker needed
  User-assigned managed identity with AcrPull       - the app pulls its image without any registry password
  Log Analytics workspace (30-day retention)
  Container Apps environment + app                 - HTTPS only, API key held as a Container Apps secret

SYNTHETIC DATA ONLY.
#>
[CmdletBinding()]
param(
    [string]$ResourceGroup = "rg-dna-predictor-demo",
    [string]$Location = "uksouth",
    [string]$App = "dna-predictor",
    [string]$Registry = "",
    [string]$Environment = "cae-dna-demo",
    [string]$Workspace = "law-dna-demo",
    [string]$Identity = "id-dna-demo",
    [string]$Tag = (Get-Date -Format "yyyyMMdd-HHmm"),
    [int]$MinReplicas = 0,
    [string]$AllowedIp = "",
    [string]$Owner = "THE DISTINCT 5 Ltd",
    [string]$ApiKey = $env:DNA_API_KEY
)
$ErrorActionPreference = "Stop"

function Invoke-Az {
    # run az and stop on failure (az is a native command, so $ErrorActionPreference alone doesn't catch it)
    & az @args
    if ($LASTEXITCODE -ne 0) { throw "az $($args -join ' ') failed (exit $LASTEXITCODE)" }
}

if (-not (Get-Command az -ErrorAction SilentlyContinue)) { throw "Install the Azure CLI first: https://aka.ms/azcli" }
$sub = az account show --query id -o tsv
if ($LASTEXITCODE -ne 0) { throw "Run 'az login' first" }
Set-Location (Resolve-Path (Join-Path $PSScriptRoot "..\.."))   # repo root = build context

if (-not $Registry) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $hash = -join ($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes("$sub$ResourceGroup")) | ForEach-Object { $_.ToString("x2") })
    $Registry = "dnademo" + $hash.Substring(0, 6)
}
$tags = @("purpose=demonstrator", "data=synthetic-only", "owner=$Owner")
Write-Host "Subscription: $(az account show --query name -o tsv)"
Write-Host "Deploying $App to $ResourceGroup in $Location (registry $Registry, tag $Tag)"

Write-Host "==> 1/8 resource providers"
foreach ($ns in "Microsoft.App", "Microsoft.OperationalInsights", "Microsoft.ContainerRegistry", "Microsoft.ManagedIdentity") {
    Invoke-Az provider register --namespace $ns --wait -o none
}
az extension add --name containerapp --upgrade --only-show-errors -o none 2>$null

Write-Host "==> 2/8 resource group"
Invoke-Az group create -n $ResourceGroup -l $Location --tags @tags -o none

Write-Host "==> 3/8 container registry (admin user disabled)"
Invoke-Az acr create -g $ResourceGroup -n $Registry -l $Location --sku Basic --admin-enabled false --tags @tags -o none
$acrId = az acr show -n $Registry --query id -o tsv
$acrServer = az acr show -n $Registry --query loginServer -o tsv

Write-Host "==> 4/8 build the image in Azure (ACR Tasks; trains the demo model, takes ~5 min)"
Invoke-Az acr build -r $Registry -t "${App}:$Tag" -t "${App}:latest" --platform linux/amd64 --timeout 3600 .

Write-Host "==> 5/8 managed identity with pull rights on the registry only"
Invoke-Az identity create -g $ResourceGroup -n $Identity -l $Location --tags @tags -o none
$idId = az identity show -g $ResourceGroup -n $Identity --query id -o tsv
$idPrincipal = az identity show -g $ResourceGroup -n $Identity --query principalId -o tsv
Invoke-Az role assignment create --assignee-object-id $idPrincipal --assignee-principal-type ServicePrincipal `
    --role AcrPull --scope $acrId -o none
Write-Host "    waiting 30 s for the role assignment to take effect"; Start-Sleep -Seconds 30

Write-Host "==> 6/8 Log Analytics workspace + Container Apps environment"
Invoke-Az monitor log-analytics workspace create -g $ResourceGroup -n $Workspace -l $Location --retention-time 30 --tags @tags -o none
$lawId = az monitor log-analytics workspace show -g $ResourceGroup -n $Workspace --query customerId -o tsv
$lawKey = az monitor log-analytics workspace get-shared-keys -g $ResourceGroup -n $Workspace --query primarySharedKey -o tsv
Invoke-Az containerapp env create -g $ResourceGroup -n $Environment -l $Location `
    --logs-workspace-id $lawId --logs-workspace-key $lawKey --tags @tags -o none

Write-Host "==> 7/8 container app"
if (-not $ApiKey) {
    $bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $ApiKey = -join ($bytes | ForEach-Object { $_.ToString("x2") })
}
if ($ApiKey.Length -lt 24) { throw "The API key must be at least 24 characters" }
az containerapp show -g $ResourceGroup -n $App -o none 2>$null
if ($LASTEXITCODE -eq 0) {
    Invoke-Az containerapp secret set -g $ResourceGroup -n $App --secrets "dna-api-key=$ApiKey" -o none
    Invoke-Az containerapp update -g $ResourceGroup -n $App --image "$acrServer/${App}:$Tag" -o none
} else {
    Invoke-Az containerapp create -g $ResourceGroup -n $App --environment $Environment `
        --image "$acrServer/${App}:$Tag" `
        --user-assigned $idId --registry-server $acrServer --registry-identity $idId `
        --ingress external --target-port 8000 --transport auto `
        --cpu 1.0 --memory 2.0Gi --min-replicas $MinReplicas --max-replicas 1 `
        --secrets "dna-api-key=$ApiKey" `
        --env-vars "DNA_API_KEY=secretref:dna-api-key" "DNA_ENV=production" `
        --tags @tags -o none
}
Invoke-Az containerapp ingress update -g $ResourceGroup -n $App --allow-insecure false -o none

Write-Host "==> 8/8 optional IP restriction"
if ($AllowedIp) {
    Invoke-Az containerapp ingress access-restriction set -g $ResourceGroup -n $App `
        --rule-name allow-demo --ip-address $AllowedIp --action Allow -o none
    Write-Host "    only $AllowedIp can reach the app"
} else {
    Write-Host "    none (anyone with the URL reaches the key prompt; the API key still guards all data)"
}

$fqdn = az containerapp show -g $ResourceGroup -n $App --query properties.configuration.ingress.fqdn -o tsv
Write-Host ""
Write-Host "Deployed."
Write-Host "  Clinic list : https://$fqdn/"
Write-Host "  Health      : https://$fqdn/api/health"
Write-Host "  API key     : $ApiKey"
Write-Host "Keep the key in a password manager; the screen asks for it once per browser session."
Write-Host "Logs:  az containerapp logs show -g $ResourceGroup -n $App --follow"
Write-Host "Remove everything:  .\deploy\azure\teardown.ps1"
