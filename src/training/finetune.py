"""微调保持预训练模型结构和完整词表，重新初始化优化器。"""
from .trainer import main as run


def main():
    run(finetune=True)


if __name__ == "__main__":
    main()
