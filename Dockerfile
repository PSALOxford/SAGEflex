FROM nvcr.io/nvidia/jax:23.08-py3

RUN apt-get update && apt-get install -y

WORKDIR /workspace

RUN pip install --upgrade pip setuptools
COPY ./requirements.txt ./requirements.txt
RUN python -m pip install -r requirements.txt

# Copy JaxMARL library and install it as an editable package
COPY ./JaxMARL ./JaxMARL
RUN pip install -e ./JaxMARL