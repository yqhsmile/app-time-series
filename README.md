# Application Time Series

Follow the instructions below to try this sample application service:

1. Prepare your local development environment with following dependencies:

   - python 3.10
   - docker
   - make
   - git

2. Switch into the `app-time-series` directory

3. Create a virtual environment based on python3.10 in the root of the repository in your local environment:

   - `python3.10 -m venv venv`

4. Switch to the virtual environment:

   - `source ./venv/bin/activate`

5. Install the dependencies for the App Functions Python SDK in the virtual environment:

   - `pip install -r requirements.txt`

6. Now we have EdgeX services up and running, the next step is to copy contents of this repository to your local environment by using following command:

   - `git clone https://github.com/edgexfoundry/app-functions-sdk-python.git`

7. Switch into the `app-functions-sdk-python` directory and switch code branch to odessa

8. Install the App Functions Python SDK in the virtual environment:

   - `pip install -e .`

9. Switch into the app-time-series directory and run the main.py. Note that we specify the common configuration file to use with the `-cc` flag.

   - `cd app-time-series`
   - `python main.py -cc ./res/common-configuration.yaml`

10. To stop the app-time-series, you can press `Ctrl+C` to stop the running process.

# Models

## 内网下载（推荐方式）

自动下载依赖

```
# 新增submodule依赖
git submodule add git@10.10.61.31:open-automation-platform/edge-platform/ai-processor/ai-models/sundial-base-128m.git  models/sundial-base-128m
git add .
git commit -m "新增sundial代码submodule依赖"
git push origin main

# ssh下载
git clone --recurse-submodules git@10.10.61.31:open-automation-platform/edge-platform/ai-processor/app-time-series.git

# https下载
git clone --recurse-submodules http://10.10.61.31:9099/open-automation-platform/edge-platform/ai-processor/app-time-series.git
```

## 外网下载

手动下载依赖

```
curl -s https://packagecloud.io/install/repositories/github/git-lfs/script.deb.sh | sudo bash

sudo apt-get install git-lfs

git lfs install

# ssh download
git clone git@hf.co:google/timesfm-2.5-200m-pytorch
git clone git@hf.co:thuml/sundial-base-128m

# https download
git clone https://huggingface.co/google/timesfm-2.5-200m-pytorch
git clone https://huggingface.co/thuml/sundial-base-128m
```
