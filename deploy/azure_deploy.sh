#!/usr/bin/env bash
# Deploy the fraud scoring API to Azure Container Apps (consumption plan, scale to zero).
#
# Prerequisites: Azure CLI (az), logged in with `az login`, and a budget alert
# already set up (see README, "Cloud deployment"). Run from the repo root.
#
#   REGISTRY=acr  ./deploy/azure_deploy.sh   # build and push to Azure Container Registry (Basic, billed daily)
#   REGISTRY=ghcr ./deploy/azure_deploy.sh   # use the public image CI pushes to ghcr.io (no registry cost)
#
# Tear everything down afterwards with:  az group delete -n "$RG" --yes --no-wait
set -euo pipefail

RG=${RG:-rg-fraud-api}
LOC=${LOC:-northeurope}                 # North Europe is the Dublin region
ENV_NAME=${ENV_NAME:-cae-fraud-api}
APP=${APP:-fraud-api}
REGISTRY=${REGISTRY:-acr}
TAG=${TAG:-$(git rev-parse --short HEAD)}

az extension add --name containerapp --upgrade --only-show-errors
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait

az group create -n "$RG" -l "$LOC" -o none
az containerapp env create -g "$RG" -n "$ENV_NAME" -l "$LOC" -o none

COMMON=(--target-port 8000 --ingress external
        --min-replicas 0 --max-replicas 1      # one replica: feature state is in process memory
        --cpu 0.5 --memory 1.0Gi -o none)

if [[ "$REGISTRY" == "acr" ]]; then
  ACR=${ACR:-acrfraud$RANDOM}           # must be globally unique, lowercase letters and digits
  az acr create -g "$RG" -n "$ACR" --sku Basic -o none
  az acr build -r "$ACR" -t "fraud-api:$TAG" . -o none   # builds in Azure, no local Docker needed
  az containerapp create -g "$RG" -n "$APP" --environment "$ENV_NAME" \
    --image "$ACR.azurecr.io/fraud-api:$TAG" \
    --registry-server "$ACR.azurecr.io" --registry-identity system \
    "${COMMON[@]}"
else
  OWNER=$(git remote get-url origin | sed -E 's#.*github.com[:/]([^/]+)/.*#\1#' | tr '[:upper:]' '[:lower:]')
  az containerapp create -g "$RG" -n "$APP" --environment "$ENV_NAME" \
    --image "ghcr.io/$OWNER/fraud-api:latest" "${COMMON[@]}"
fi

FQDN=$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)
echo "Deployed: https://$FQDN"
echo "Check:    curl https://$FQDN/health"
echo "Measure:  python tools/measure_latency.py https://$FQDN -n 100 --label azure_warm"
