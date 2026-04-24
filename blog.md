# Implement fault-tolerant Ray training with S3 checkpointing on Red Hat OpenShift AI

<!-- 
BLOG METADATA (for Workfront submission):
- Target: Red Hat Developer blog (developers.redhat.com/blog)
- Audience: ML engineers, data scientists, platform engineers using RHOAI
- Primary CTA: Try Red Hat OpenShift AI
- Secondary CTA: Explore Ray Train documentation
- Keywords: Ray checkpointing, RHOAI, fault tolerance, distributed training, S3 storage
-->

When training machine learning models on distributed systems, job interruptions are inevitable. Whether due to node failures, preemption, or manual stops, losing hours of training progress is costly. Ray Train's checkpointing feature solves this by periodically saving model state to persistent storage, allowing training to resume exactly where it left off. That pattern pays off especially when training runs under workload queuing such as [Kueue](https://kueue.sigs.k8s.io/), where jobs can be **preempted** or **evicted** so the cluster can honor priorities and quotas—checkpoints ensure that work is not lost when the orchestrator reshapes who is allowed to run.

**Primary CTA: [Start a Red Hat OpenShift AI trial](https://www.redhat.com/en/technologies/cloud-computing/openshift/openshift-ai/trial)**

In this tutorial, you'll learn how to implement fault-tolerant training on [Red Hat OpenShift AI](https://www.redhat.com/en/technologies/cloud-computing/openshift/openshift-ai) by:

- Configuring S3 storage for model checkpoints
- Writing a Ray Train script that automatically saves and restores checkpoints
- Submitting and managing Ray jobs from a Jupyter notebook using the CodeFlare SDK
- Demonstrating checkpoint resume after deleting and resubmitting the RayJob

## Prerequisites

Before you begin, you'll need:

- Access to Red Hat OpenShift AI with a Data Science Project
- An AWS S3 bucket (must already exist in your AWS account)
- The `oc` CLI installed and configured
- Basic familiarity with PyTorch and Ray

## Grant workbench permissions

The workbench service account needs permission to create RayJob resources. Run this command once with admin access:

```
oc adm policy add-role-to-user admin system:serviceaccount:your-namespace:your-namespace-wb -n your-namespace
```

Replace `your-namespace` with your actual project namespace.

<!-- SUGGESTION: The above could be a collapsible "Note" or "Important" section in the final blog -->

## Create the training script

The complete training script—including the full `train_func`, MNIST data loading, and `TorchTrainer` setup—lives in the [CodeFlare SDK](https://github.com/project-codeflare/codeflare-sdk) repository at [`demo-notebooks/guided-demos/train_with_checkpoints.py`](https://github.com/project-codeflare/codeflare-sdk/blob/main/demo-notebooks/guided-demos/train_with_checkpoints.py). Copy or download that file for your Ray job; the following excerpts describe the checkpoint flow. If the file is not visible in the default branch yet, it is still under review and will appear at that path once the change merges.

At a high level, the script saves checkpoints after each epoch and restores from an existing checkpoint when the job restarts. Ray Train's `train.get_checkpoint()` function automatically provides the latest checkpoint if one exists at the configured storage path.

Here's the key checkpoint logic (see the linked script for imports, model setup, and the full training loop):

```python
from ray import train
from ray.train import Checkpoint

def train_func(config):
    # ... model and data setup ...
    
    # Check for existing checkpoint
    start_epoch = 0
    checkpoint = train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            checkpoint_dict = torch.load(os.path.join(checkpoint_dir, "checkpoint.pt"))
            model.load_state_dict(checkpoint_dict["model_state_dict"])
            optimizer.load_state_dict(checkpoint_dict["optimizer_state_dict"])
            start_epoch = checkpoint_dict["epoch"] + 1
            print(f"RESUMING FROM CHECKPOINT - Starting at epoch {start_epoch}")
    else:
        print("NO CHECKPOINT FOUND - Starting fresh training")
    
    # Training loop
    for epoch in range(start_epoch, epochs):
        # ... training code ...
        
        # Save checkpoint after each epoch
        with tempfile.TemporaryDirectory() as tmpdir:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            }, os.path.join(tmpdir, "checkpoint.pt"))
            
            train.report(
                metrics={"loss": avg_loss, "epoch": epoch},
                checkpoint=Checkpoint.from_directory(tmpdir)
            )
```

The `TorchTrainer` is configured to store checkpoints in S3:

```python
from ray.train import RunConfig, CheckpointConfig, ScalingConfig
from ray.train.torch import TorchTrainer

STORAGE_PATH = f"s3://{os.environ['AWS_S3_BUCKET']}/ray-checkpoints/mnist-demo"

trainer = TorchTrainer(
    train_func,
    train_loop_config={"epochs": 10, "batch_size": 64},
    scaling_config=ScalingConfig(num_workers=1, use_gpu=False),
    run_config=RunConfig(
        name="mnist-checkpointing-run",
        storage_path=STORAGE_PATH,
        checkpoint_config=CheckpointConfig(num_to_keep=3),
    ),
)
```

**Secondary CTA: [Learn more about Ray Train checkpointing](https://docs.ray.io/en/latest/train/user-guides/checkpoints.html)**

## Submit jobs from a Jupyter notebook

With the training script ready, you can submit and manage Ray jobs using the CodeFlare SDK. First, set up authentication and create a Ray cluster:

```python
from codeflare_sdk import Cluster, ClusterConfiguration, RayJob, set_api_client
from kube_authkit import AuthConfig, get_k8s_client

NAMESPACE = "your-namespace"
CLUSTER_NAME = "checkpoint-demo-cluster"

auth_config = AuthConfig(
    method="openshift",
    k8s_api_host="https://api.your-cluster.com:6443",
    token="sha256~YOUR_TOKEN",
    verify_ssl=False,
)
api_client = get_k8s_client(config=auth_config)
set_api_client(api_client)

cluster = Cluster(ClusterConfiguration(
    name=CLUSTER_NAME,
    namespace=NAMESPACE,
    num_workers=2,
    head_cpu_requests=2,
    head_cpu_limits=4,
    head_memory_requests=4,
    head_memory_limits=8,
    worker_cpu_requests=2,
    worker_cpu_limits=4,
    worker_memory_requests=4,
    worker_memory_limits=8,
))
cluster.apply()
cluster.wait_ready()
```

<!-- NOTE: RayCluster status can be checked via cluster.status() in notebook or oc get rayclusters -->

Then submit the RayJob, passing your S3 credentials to the Ray workers:

```python
# Set your AWS credentials
# WARNING: Do not commit credentials to version control. For production,
# use RHOAI Data Connections or OpenShift Secrets instead.
AWS_CREDENTIALS = {
    "AWS_ACCESS_KEY_ID": "your-access-key",
    "AWS_SECRET_ACCESS_KEY": "your-secret-key",
    "AWS_DEFAULT_REGION": "us-east-1",
    "AWS_S3_BUCKET": "your-bucket-name",
}

# If using temporary credentials (SSO/federated), add the session token:
# AWS_CREDENTIALS["AWS_SESSION_TOKEN"] = "your-session-token"

job = RayJob(
    job_name="checkpointing-job",
    cluster_name=CLUSTER_NAME,
    namespace=NAMESPACE,
    entrypoint="python train_with_checkpoints.py",
    runtime_env={
        "working_dir": "./",
        "pip": ["torch", "torchvision", "s3fs", "pyarrow"],
        "env_vars": {
            **AWS_CREDENTIALS,
            "RAY_TRAIN_WORKER_GROUP_START_TIMEOUT_S": "120",
        },
    },
)
job.submit()
```

## Monitor job progress

You can monitor the job status using the RayJob object:

```python
job.status()
```

To view detailed job logs, access the Ray dashboard. Get the dashboard URL from the cluster:

```python
print(f"Ray Dashboard: {cluster.cluster_dashboard_uri()}")
```

Open the dashboard URL in your browser and navigate to the **Jobs** tab to see job logs in real-time.

<!-- SCREENSHOT: Ray Dashboard - Jobs tab showing the running job
Alt text: "Ray Dashboard Jobs tab showing currently running jobs" -->
![Alt text: Ray dashboard Jobs tab showing checkpointing run logs.](ray_dashboard.png)

When the job runs for the first time, you'll see output like:

```
NO CHECKPOINT FOUND - Starting fresh training from epoch 0
Epoch 0/9: loss=0.1137 [Checkpoint saved to S3]
Epoch 1/9: loss=0.0387 [Checkpoint saved to S3]
```

<!-- SCREENSHOT: Job logs showing "NO CHECKPOINT FOUND - Starting fresh training from epoch 0" and checkpoint saved messages
Alt text: "Training logs showing fresh start with no checkpoint found and checkpoints being saved to S3" -->
![Alt text: Training logs showing fresh start with no checkpoint found and checkpoints being saved to S3](ray_dashboard_no_checkpoint.png)

## Demonstrate checkpoint resume

This tutorial uses a **RayJob** without Kueue in the loop, and dashboard **pause / resume** does not reliably stop the Ray driver you see under the Ray dashboard **Jobs** tab—so the demo uses **delete and resubmit** instead: checkpoints already on S3 survive the delete, and the next submission restores from them.

After the first submission, wait until logs show at least **one full epoch** (for example `Epoch 0/9`) **and** a checkpoint written to S3—use the Ray dashboard **Jobs** tab or `job.status()` before continuing.

Delete the RayJob from the OpenShift Data Science UI, or from the notebook:

```python
job.delete()
```

Then submit again using the **same** `RayJob` parameters as before (`job_name`, `cluster_name`, `namespace`, `entrypoint`, and `runtime_env`—and the same S3-backed `storage_path` / run name inside your training script so Ray Train finds prior checkpoints):

```python
job = RayJob(
    job_name="checkpointing-job",
    cluster_name=CLUSTER_NAME,
    namespace=NAMESPACE,
    entrypoint="python train_with_checkpoints.py",
    runtime_env={
        "working_dir": "./",
        "pip": ["torch", "torchvision", "s3fs", "pyarrow"],
        "env_vars": {
            **AWS_CREDENTIALS,
            "RAY_TRAIN_WORKER_GROUP_START_TIMEOUT_S": "120",
        },
    },
)
job.submit()
```

<!-- SCREENSHOT: ODH Dashboard - RayJob delete or detail actions (optional)
Alt text: "OpenShift Data Science RayJob detail page with delete or similar actions" -->
![Alt text: OpenShift Data Science RayJob detail page with delete or similar actions](odh-dashboard-with-running-job.png)

When the second run starts, the logs will show that training resumes from the last checkpoint:

```
RESUMING FROM CHECKPOINT - Starting at epoch 2
Previous loss: 0.0387
Epoch 2/9: loss=0.0214 [Checkpoint saved to S3]
```

<!-- SCREENSHOT: Job logs showing "RESUMING FROM CHECKPOINT - Starting at epoch 2" message
Alt text: "Training logs showing successful resume from S3 checkpoint at epoch 2" -->
![Alt text: Training logs showing successful resume from S3 checkpoint at epoch 2](ray_dashboard-resuming_from_checkpoint.png)

This confirms that the model state, optimizer state, and training progress were all preserved across the job restart.

<!-- SUGGESTION: Add a diagram here showing the checkpoint flow:
1. Job starts → checks S3 → no checkpoint → starts at epoch 0
2. Training runs → saves checkpoint after each epoch
3. RayJob deleted (UI or job.delete())
4. RayJob resubmitted → checks S3 → finds checkpoint → resumes at epoch N
-->
![Alt text: Checkpointing flow with S3](flow.png)

## Clean up resources

After completing the demo, clean up the Ray cluster and job using the ODH Dashboard or programmatically:

```python
job.delete()
cluster.down()
```

<!-- SCREENSHOT: ODH Dashboard - Delete confirmation dialog for RayJob
Alt text: "RHOAI Dashboard showing the delete confirmation dialog for a RayJob" -->
![Alt text: RHOAI Dashboard showing the delete confirmation dialog for a RayJob](dashboard_delete.png)

If you no longer need to submit RayJobs from this workbench, you can also remove the admin permission granted earlier:

```
oc adm policy remove-role-from-user admin system:serviceaccount:your-namespace:your-namespace-wb -n your-namespace
```

## Manage checkpoint storage

Ray Train creates checkpoint directories that accumulate over time. The `CheckpointConfig(num_to_keep=3)` setting limits checkpoints within a single run, but old runs persist in S3.

To clean up old checkpoints:

```
aws s3 rm s3://your-bucket/ray-checkpoints/ --recursive
```

For production workloads, consider setting up an S3 lifecycle policy to automatically delete objects older than a specified number of days.

## Summary

You've learned how to implement fault-tolerant Ray training on Red Hat OpenShift AI by:

- Configuring S3 storage for model checkpoints
- Writing training code that automatically saves and restores checkpoints
- Submitting Ray jobs from notebooks using the CodeFlare SDK
- Verifying checkpoint resume after delete and resubmit

This pattern is essential for production ML workloads where training jobs may run for hours or days and need to survive interruptions gracefully—including preemption when those jobs are admitted and managed by Kueue or similar schedulers.

For more examples of Ray on RHOAI, explore the [CodeFlare SDK demo notebooks](https://github.com/project-codeflare/codeflare-sdk/tree/main/demo-notebooks). To learn more about Ray Train's checkpointing capabilities, see the [Ray documentation](https://docs.ray.io/en/latest/train/user-guides/persistent-storage.html).

<!-- 
FILES TO EXTRACT FOR FINAL SUBMISSION:
1. train_with_checkpoints.py - The full training script (see instructions.md for complete code)
   - Could be hosted in a GitHub repo and linked from the blog
   - Alternatively, include in a "Resources" section at the end

REVIEW CHECKLIST:
- [ ] Headline uses sentence case
- [ ] First paragraph explains value to reader
- [ ] Code snippets use monospace font (not backticks in final Drupal)
- [ ] All product names follow OPL (Red Hat OpenShift AI, not RHOAI in visible text)
- [ ] CTAs link to redhat.com properties
- [ ] Alt text provided for any images
- [ ] Reviewed by technical SME
- [ ] Reviewed by business unit contact

RELATED JIRA:
- Epic: RHOAIENG-57679 (Ray Checkpointing Blog and Documentation)
- Parent: RHAISTRAT-404 (Create checkpointing notebook for Ray on RHOAI)
-->
