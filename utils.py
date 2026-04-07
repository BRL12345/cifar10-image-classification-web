import torch

# =========================
# 保存模型
# =========================
def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"模型已保存到: {path}")


# =========================
# 加载模型
# =========================
def load_model(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    print(f"模型已加载: {path}")
    return model