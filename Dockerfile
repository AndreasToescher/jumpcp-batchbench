FROM python:3.11.18-slim

WORKDIR /submission

# same torch build as the official batchbench-baselines template
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu126 \
        torch==2.13.0+cu126 \
        torchvision==0.28.0+cu126

COPY requirements.txt /submission/requirements.txt
RUN pip install --no-cache-dir -r /submission/requirements.txt

COPY submission.py jcp_pipeline.py features.py /submission/
COPY assets/ /submission/assets/
COPY assets.sha256 LICENSE LICENSES.md /submission/
COPY licenses/ /submission/licenses/
COPY docs/credits.md /submission/docs/

ENV PYTHONPATH=/submission
