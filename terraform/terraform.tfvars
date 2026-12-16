export REGION=us-east-2
cat > terraform/terraform.tfvars <<EOF
region = "$REGION"

capacity_block_nodepools = {
    "neuron-trn2" = {
        reservation_id = "cr-005851e416a4a1278"
        instance_type = "trn2.48xlarge"
        az = "us-east-2b"
        node_count = 1
        hardware = "neuron"
    }
}
EOF