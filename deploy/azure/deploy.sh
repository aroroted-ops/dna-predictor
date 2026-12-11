#!/usr/bin/env bash
# Deploy the DNA predictor demonstrator to Azure Container Apps (UK South).
#
#   az login
#   ./deploy/azure/deploy.sh                       # defaults below
#   ALLOWED_IP=203.0.113.10 ./deploy/azure/deploy.sh   # only that IP can reach the demo
#
# What it creates (all in one resource group, so teardown.sh removes everything):
#   Azure Container Registry (Basic, admin user OFF)  - image built in the cloud by ACR Tasks, no local Docker needed
#   User-assigned managed identity with AcrPull       - the app pulls its image without any registry password
#   Log Analytics workspace (30-day retention)       - container logs (access log has no patient data)
#   Container Apps environment + app                 - HTTPS only, API key held as a Container Apps secret
#
# SYNTHETIC DATA ONLY. Approx cost while idle: ACR Basic ~£4/month; the app scales to zero.
set -euo pipefail

RG="${RG:-rg-dna-predictor-demo}"
LOCATION="${LOCATION:-uksouth}"
APP="${APP:-dna-predictor}"
SUFFIX="${SUFFIX:-$(printf '%s' "$(az account show --query id -o tsv)$RG" | sha256sum | cut -c1-6)}"
ACR="${ACR:-dnademo${SUFFIX}}"
ENVNAME="${ENVNAME:-cae-dna-demo}"
LAW="${LAW:-law-dna-demo}"
IDENTITY="${IDENTITY:-id-dna-demo}"
TAG="${TAG:-$(date +%Y%m%d-%H%M)}"
MIN_REPLICAS="${MIN_REPLICAS:-0}"     # 0 = scale to zero when idle (first request then takes ~30-60 s)
ALLOWED_IP="${ALLOWED_IP:-}"          # optional: restrict ingress to one IP or CIDR
OWNER="${OWNER:-THE DISTINCT 5 Ltd}"
TAGS=(purpose=demonstrator data=synthetic-only owner="$OWNER")

cd "$(dirname "$0")/../.."           # repo root = build context
command -v az >/dev/null || { echo "Install the Azure CLI first: https://aka.ms/azcli"; exit 1; }
az account show -o none 2>/dev/null || { echo "Run 'az login' first"; exit 1; }
echo "Subscription: $(az account show --query name -o tsv)"
echo "Deploying $APP to $RG in $LOCATION (registry $ACR, tag $TAG)"

echo "==> 1/8 resource providers"
for ns in Microsoft.App Microsoft.OperationalInsights Microsoft.ContainerRegistry Microsoft.ManagedIdentity; do
  az provider register --namespace "$ns" --wait -o none
done
az extension add --name containerapp --upgrade --only-show-errors -o none 2>/dev/null || true

echo "==> 2/8 resource group"
az group create -n "$RG" -l "$LOCATION" --tags "${TAGS[@]}" -o none

echo "==> 3/8 container registry (admin user disabled)"
az acr create -g "$RG" -n "$ACR" -l "$LOCATION" --sku Basic --admin-enabled false --tags "${TAGS[@]}" -o none
ACR_ID=$(az acr show -n "$ACR" --query id -o tsv)
ACR_SERVER=$(az acr show -n "$ACR" --query loginServer -o tsv)

echo "==> 4/8 build the image in Azure (ACR Tasks; trains the demo model, takes ~5 min)"
az acr build -r "$ACR" -t "$APP:$TAG" -t "$APP:latest" --platform linux/amd64 --timeout 3600 .

echo "==> 5/8 managed identity with pull rights on the registry only"
az identity create -g "$RG" -n "$IDENTITY" -l "$LOCATION" --tags "${TAGS[@]}" -o none
ID_ID=$(az identity show -g "$RG" -n "$IDENTITY" --query id -o tsv)
ID_PRINCIPAL=$(az identity show -g "$RG" -n "$IDENTITY" --query principalId -o tsv)
az role assignment create --assignee-object-id "$ID_PRINCIPAL" --assignee-principal-type ServicePrincipal \
  --role AcrPull --scope "$ACR_ID" -o none
echo "    waiting 30 s for the role assignment to take effect"; sleep 30

echo "==> 6/8 Log Analytics workspace + Container Apps environment"
az monitor log-analytics workspace create -g "$RG" -n "$LAW" -l "$LOCATION" --retention-time 30 --tags "${TAGS[@]}" -o none
LAW_ID=$(az monitor log-analytics workspace show -g "$RG" -n "$LAW" --query customerId -o tsv)
LAW_KEY=$(az monitor log-analytics workspace get-shared-keys -g "$RG" -n "$LAW" --query primarySharedKey -o tsv)
az containerapp env create -g "$RG" -n "$ENVNAME" -l "$LOCATION" \
  --logs-workspace-id "$LAW_ID" --logs-workspace-key "$LAW_KEY" --tags "${TAGS[@]}" -o none

echo "==> 7/8 container app"
API_KEY="${DNA_API_KEY:-$(openssl rand -hex 24 2>/dev/null || python3 -c 'import secrets; print(secrets.token_hex(24))')}"
[ ${#API_KEY} -ge 24 ] || { echo "DNA_API_KEY must be at least 24 characters"; exit 1; }
if az containerapp show -g "$RG" -n "$APP" -o none 2>/dev/null; then
  az containerapp secret set -g "$RG" -n "$APP" --secrets "dna-api-key=$API_KEY" -o none
  az containerapp update -g "$RG" -n "$APP" --image "$ACR_SERVER/$APP:$TAG" -o none
else
  az containerapp create -g "$RG" -n "$APP" --environment "$ENVNAME" \
    --image "$ACR_SERVER/$APP:$TAG" \
    --user-assigned "$ID_ID" --registry-server "$ACR_SERVER" --registry-identity "$ID_ID" \
    --ingress external --target-port 8000 --transport auto \
    --cpu 1.0 --memory 2.0Gi --min-replicas "$MIN_REPLICAS" --max-replicas 1 \
    --secrets "dna-api-key=$API_KEY" \
    --env-vars "DNA_API_KEY=secretref:dna-api-key" "DNA_ENV=production" \
    --tags "${TAGS[@]}" -o none
fi
# HTTPS only (plain HTTP is refused, not redirected)
az containerapp ingress update -g "$RG" -n "$APP" --allow-insecure false -o none

echo "==> 8/8 optional IP restriction"
if [ -n "$ALLOWED_IP" ]; then
  az containerapp ingress access-restriction set -g "$RG" -n "$APP" \
    --rule-name allow-demo --ip-address "$ALLOWED_IP" --action Allow -o none
  echo "    only $ALLOWED_IP can reach the app"
else
  echo "    none (anyone with the URL reaches the sign-in prompt; the API key still guards all data)"
fi

FQDN=$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)
cat <<EOF

Deployed.
  Clinic list : https://$FQDN/
  Health      : https://$FQDN/api/health
  API key     : $API_KEY
Keep the key in a password manager; the screen asks for it once per browser session.
It is stored as a Container Apps secret, not in the image. Rotate it with:
  az containerapp secret set -g $RG -n $APP --secrets dna-api-key=<new key>
  az containerapp revision restart -g $RG -n $APP --revision \$(az containerapp show -g $RG -n $APP --query properties.latestRevisionName -o tsv)
Logs:  az containerapp logs show -g $RG -n $APP --follow
Remove everything:  ./deploy/azure/teardown.sh
EOF
