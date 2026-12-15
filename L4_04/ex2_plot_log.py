# -*- coding: utf-8 -*-
import re
import matplotlib.pyplot as plt

def parse_log_file(logfile):
    steps, train_loss = [], []
    eval_steps, eval_loss = [], []
    mem_steps, mem_alloc, mem_reserved = [], [], []

    with open(logfile, "r", encoding="utf-8") as f:
        for line in f:
            # Train loss
            m = re.search(r"Step (\d+).*Train loss=([\d\.N/A]+)", line)
            if m:
                step = int(m.group(1))
                loss_str = m.group(2)
                if loss_str != "N/A":
                    loss = float(loss_str)
                    steps.append(step)
                    train_loss.append(loss)

                # 显存记录用单独的步数列表
                mem_match = re.search(r"memory_allocated=([\d\.]+)MB.*memory_reserved=([\d\.]+)MB", line)
                if mem_match:
                    mem_steps.append(step)
                    mem_alloc.append(float(mem_match.group(1)))
                    mem_reserved.append(float(mem_match.group(2)))

            # Eval loss
            m2 = re.search(r"Step (\d+).*Eval loss=([\d\.]+)", line)
            if m2:
                step = int(m2.group(1))
                eval_steps.append(step)
                eval_loss.append(float(m2.group(2)))

    return steps, train_loss, eval_steps, eval_loss, mem_steps, mem_alloc, mem_reserved


def plot_metrics(steps, train_loss, eval_steps, eval_loss,
                 mem_steps, mem_alloc, mem_reserved,
                 output_file="training_curves.png"):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # Loss 曲线
    axes[0].plot(steps, train_loss, label="Train Loss", color="blue")
    if eval_steps and eval_loss:
        axes[0].plot(eval_steps, eval_loss, label="Eval Loss", linestyle="--", color="orange")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Evaluation Loss")
    axes[0].legend()
    axes[0].grid(True)

    # 显存曲线
    if mem_steps and mem_alloc and mem_reserved:
        axes[1].plot(mem_steps, mem_alloc, label="Allocated Memory (MB)", color="red")
        axes[1].plot(mem_steps, mem_reserved, label="Reserved Memory (MB)", linestyle="--", color="green")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Memory (MB)")
    axes[1].set_title("GPU Memory Usage")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    print(f"✅ 图像已保存到 {output_file}")


if __name__ == "__main__":
    logfile = "train.log"
    steps, train_loss, eval_steps, eval_loss, mem_steps, mem_alloc, mem_reserved = parse_log_file(logfile)
    plot_metrics(steps, train_loss, eval_steps, eval_loss, mem_steps, mem_alloc, mem_reserved,
                 output_file="training_curves.png")
