#!/bin/bash

# Docker run script for SAGEflex with GPU/CPU options

show_help() {
    echo "Usage: $0 [OPTIONS] [COMMAND]"
    echo ""
    echo "Options:"
    echo "  --gpu         Use GPU-enabled container (requires nvidia-docker)"
    echo "  --cpu         Use CPU-only container"
    echo "  --auto        Auto-detect (tries GPU, falls back to CPU)"
    echo "  --build       Force rebuild of container"
    echo "  --help        Show this help message"
    echo ""
    echo "Commands:"
    echo "  bash          Start interactive bash session (default)"
    echo "  jupyter       Start Jupyter notebook server"
    echo "  test          Run test script"
    echo "  python <file> Run specific Python file"
    echo ""
    echo "Examples:"
    echo "  $0 --gpu bash                    # GPU container with bash"
    echo "  $0 --cpu jupyter                 # CPU container with Jupyter"
    echo "  $0 --auto python test.py         # Auto-detect and run test.py"
    echo "  $0 --gpu --build bash            # Rebuild GPU container and start bash"
}

# Default values
MODE="auto"
BUILD_FLAG=""
COMMAND="bash"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu)
            MODE="gpu"
            shift
            ;;
        --cpu)
            MODE="cpu"
            shift
            ;;
        --auto)
            MODE="auto"
            shift
            ;;
        --build)
            BUILD_FLAG="--build"
            shift
            ;;
        --help)
            show_help
            exit 0
            ;;
        jupyter)
            COMMAND="jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser --allow-root"
            shift
            ;;
        python)
            if [[ -n "$2" ]]; then
                COMMAND="python $2"
                shift 2
            else
                echo "Error: python command requires a file argument"
                exit 1
            fi
            ;;
        test)
            COMMAND="python test.py"
            shift
            ;;
        bash|sh)
            COMMAND="bash"
            shift
            ;;
        *)
            # Handle any remaining arguments as part of the command
            COMMAND="$*"
            break
            ;;
    esac
done

# Function to check if nvidia-docker is available
check_nvidia_docker() {
    if command -v nvidia-smi &> /dev/null && docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi &> /dev/null; then
        return 0
    else
        return 1
    fi
}

# Determine which service to use
case $MODE in
    gpu)
        if check_nvidia_docker; then
            SERVICE="sageflex-gpu"
            echo "Using GPU-enabled container"
        else
            echo "Error: GPU mode requested but nvidia-docker not available"
            echo "Install nvidia-docker2 or use --cpu or --auto mode"
            exit 1
        fi
        ;;
    cpu)
        SERVICE="sageflex-cpu"
        echo "Using CPU-only container"
        ;;
    auto)
        if check_nvidia_docker; then
            SERVICE="sageflex-gpu"
            echo "GPU available - using GPU-enabled container"
        else
            SERVICE="sageflex-cpu"
            echo "GPU not available - using CPU-only container"
        fi
        ;;
esac

# Run the appropriate docker-compose command
if [[ "$COMMAND" == "bash" ]]; then
    docker-compose run --rm $BUILD_FLAG $SERVICE $COMMAND
elif [[ "$COMMAND" == *"jupyter"* ]]; then
    echo "Starting Jupyter server..."
    echo "Access at: http://localhost:8888"
    docker-compose run --rm -p 8888:8888 $BUILD_FLAG $SERVICE $COMMAND
else
    docker-compose run --rm $BUILD_FLAG $SERVICE $COMMAND
fi
