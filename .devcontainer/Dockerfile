# Dockerfile: builds this project's lightweight Python 3.12 + MuJoCo dev environment.
# Container and image names aren't set here: see devcontainer.json.

# --- Baseline ---
# :SP: replaces the Workbench ROS 2 Jazzy base with lightweight Python 3.12 (no ROS 2 needed)
FROM python:3.12-slim

# :ST: apt never stops to ask questions during the build
ARG DEBIAN_FRONTEND=noninteractive

# :ST: UID 1000 matches your WSL user, so files made in the container aren't owned by root
ARG DEV_USER=ubuntu

# :ST: basic dev tools, Git LFS, and sim health-check tools (glxinfo, file)
RUN apt-get update && apt-get install -y --no-install-recommends \
        sudo git git-lfs curl file less ca-certificates \
        mesa-utils \
    && rm -rf /var/lib/apt/lists/*

# :SP: OpenGL, EGL and GLFW libraries required by MuJoCo rendering and viewer
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libegl1 libgles2 libglfw3 \
        libx11-6 libxext6 libxrandr2 libxinerama1 libxcursor1 libxi6 \
    && rm -rf /var/lib/apt/lists/*

# :SP: python:3.12-slim has no default ubuntu user; create it at UID/GID 1000 with passwordless sudo
RUN groupadd --gid 1000 ${DEV_USER} \
    && useradd --uid 1000 --gid 1000 -m -s /bin/bash ${DEV_USER} \
    && echo "${DEV_USER} ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/${DEV_USER} \
    && chmod 0440 /etc/sudoers.d/${DEV_USER}

# :ST: copy only the pin list, so code edits never force a full rebuild
COPY requirements.txt /tmp/requirements.txt

# :ST: install the pinned Python packages globally (no PIP_USER=1, so pre-commit hooks work cleanly)
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# --- Project additions ---

# :SP: the project sits on the Windows drive, so its files belong to another user; without this
# Git refuses to work in the folder and the commit hook can't install
RUN git config --system --add safe.directory '*'

# :SP: keep Python logs unbuffered so terminal output shows immediately
ENV PYTHONUNBUFFERED=1
