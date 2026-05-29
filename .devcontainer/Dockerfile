# syntax=docker/dockerfile:1

FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04
WORKDIR /code
RUN apt update && apt install -y python3 python3-pip ffmpeg curl graphviz wget git
RUN python3 -m pip install --no-cache-dir --break-system-packages ipykernel jupyterlab pyzmq
COPY requirements.txt requirements.txt
RUN python3 -m pip install --no-cache-dir --break-system-packages -r requirements.txt
