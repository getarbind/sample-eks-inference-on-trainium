#!/bin/bash
set -euxo pipefail

# 1. Swap Configuration (2GB)
dd if=/dev/zero of=/swapfile bs=1M count=2048
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab

# 2. Package Installation & HashiCorp Repo
dnf install -y dnf-plugins-core git jq zip unzip tar gzip openssl tmux python3.11
dnf config-manager --add-repo https://rpm.releases.hashicorp.com/AmazonLinux/hashicorp.repo
dnf install -y terraform

# 3. Kubectl & Helm
KUBECTL_VERSION=$(curl -L -s https://dl.k8s.io/release/stable.txt)
curl -fsSLo /tmp/kubectl "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl"
install -o root -g root -m 0755 /tmp/kubectl /usr/local/bin/kubectl
rm -f /tmp/kubectl

curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | env HELM_INSTALL_DIR=/usr/local/bin bash

# 4. Clone repo as ec2-user
sudo -u ec2-user git clone https://github.com/aws-samples/sample-eks-inference-on-trainium.git
cd sample-eks-inference-on-trainium
terraform version; kubectl version --client; helm version --short; aws --version



====

sudo su - ec2-user

until [ -f /var/tmp/runner-ready ]; do echo "Waiting for runner to be ready..."; sleep 10; done


# View the full output (stdout/stderr) of your bootstrap script
cat /var/log/cloud-init-output.log


# 1. Clear previous cloud-init run cache and logs
sudo cloud-init clean --logs

# 2. Re-run cloud-init stages
sudo cloud-init init
sudo cloud-init modules --mode config
sudo cloud-init modules --mode final