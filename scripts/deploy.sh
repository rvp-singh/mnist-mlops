
#!/bin/bash

set -euo pipefail

IMAGE="ghcr.io/rvp-singh/mnist-mlops:latest"
CONTAINER="mnist-api-ghcr"
BACKUP="mnist-api-ghcr-backup"
PORT="8002"

exec 9>"$HOME/.mnist-deploy.lock"
flock -n 9 || exit 0

echo "========================================"
echo "Deployment check: $(date)"
echo "========================================"

check_health() {
    for i in $(seq 1 30); do
        if curl -fsS --max-time 2 \
            "http://127.0.0.1:${PORT}/health" \
            > /dev/null; then
            return 0
        fi
        sleep 2
    done
    return 1
}

# Avoid overwriting a backup from an interrupted deployment
if docker container inspect "$BACKUP" >/dev/null 2>&1; then
    echo "Backup container exists. Manual inspection required."
    exit 1
fi

# Download the latest image
docker pull "$IMAGE"

NEW_IMAGE=$(docker image inspect "$IMAGE" --format '{{.Id}}')

CURRENT_IMAGE=$(docker inspect "$CONTAINER" \
    --format '{{.Image}}' 2>/dev/null || true)

echo "Current image: $CURRENT_IMAGE"
echo "Latest image:  $NEW_IMAGE"

# Skip deployment if the current container is up to date
if [ "$CURRENT_IMAGE" = "$NEW_IMAGE" ]; then
    if check_health; then
        echo "Application is already up to date and healthy."
        exit 0
    fi
fi

echo "Deploying latest image..."

# Preserve the existing container for rollback
if docker container inspect "$CONTAINER" >/dev/null 2>&1; then
    docker stop "$CONTAINER"
    docker rename "$CONTAINER" "$BACKUP"
fi

# Start the new container and verify health
if docker run -d \
    --name "$CONTAINER" \
    --restart unless-stopped \
    -p "127.0.0.1:${PORT}:8000" \
    "$NEW_IMAGE" && check_health; then

    echo "Deployment successful."

    if docker container inspect "$BACKUP" >/dev/null 2>&1; then
        docker rm "$BACKUP"
    fi

else
    echo "Deployment failed. Rolling back..."

    docker rm -f "$CONTAINER" 2>/dev/null || true

    if docker container inspect "$BACKUP" >/dev/null 2>&1; then
        docker rename "$BACKUP" "$CONTAINER"
        docker start "$CONTAINER"

        if check_health; then
            echo "Previous container restored successfully."
        else
            echo "Rollback health check failed."
        fi
    fi

    exit 1
fi
