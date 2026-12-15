import sys
import subprocess
import importlib.util

def check_python_version():
    """检查Python版本"""
    print("🐍 Python版本检查:")
    print(f"版本: {sys.version}")
    if sys.version_info < (3, 8):
        print("❌ Python版本过低，需要3.8+")
        return False
    else:
        print("✅ Python版本符合要求")
        return True

def check_package(package_name, import_name=None):
    """检查包是否安装"""
    if import_name is None:
        import_name = package_name
    
    try:
        spec = importlib.util.find_spec(import_name)
        if spec is not None:
            module = importlib.import_module(import_name)
            version = getattr(module, '__version__', '未知')
            print(f"✅ {package_name}: {version}")
            return True
        else:
            print(f"❌ {package_name}: 未安装")
            return False
    except ImportError:
        print(f"❌ {package_name}: 导入失败")
        return False

def check_gpu():
    """检查GPU环境"""
    print("\n🎮 GPU环境检查:")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            print(f"✅ CUDA可用，GPU数量: {gpu_count}")
            for i in range(gpu_count):
                props = torch.cuda.get_device_properties(i)
                print(f"  GPU {i}: {props.name}")
                print(f"    显存: {props.total_memory / 1e9:.1f} GB")
            return True
        else:
            print("⚠️  CUDA不可用，将使用CPU（性能较差）")
            return False
    except Exception as e:
        print(f"❌ GPU检查失败: {e}")
        return False

def check_dependencies():
    """检查所有依赖"""
    print("\n📦 依赖包检查:")
    packages = [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("datasets", "datasets"),
        ("accelerate", "accelerate"),
        ("peft", "peft"),
        ("bitsandbytes", "bitsandbytes"),
        ("wandb", "wandb"),
    ]
    
    all_ok = True
    for pkg, imp in packages:
        if not check_package(pkg, imp):
            all_ok = False
    
    return all_ok

def test_basic_functionality():
    """测试基本功能"""
    print("\n🔧 功能测试:")
    try:
        # 测试transformers
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        print("✅ Transformers加载成功")
        
        # 测试torch
        import torch
        x = torch.randn(3, 3)
        y = torch.randn(3, 3)
        z = torch.matmul(x, y)
        print("✅ PyTorch计算成功")
        
        # 测试CUDA
        if torch.cuda.is_available():
            x_gpu = x.cuda()
            y_gpu = y.cuda()
            z_gpu = torch.matmul(x_gpu, y_gpu)
            print("✅ GPU计算成功")
        
        return True
    except Exception as e:
        print(f"❌ 功能测试失败: {e}")
        return False

def main():
    print("=" * 60)
    print("大模型微调环境验证工具")
    print("=" * 60)
    
    # 执行检查
    py_ok = check_python_version()
    gpu_ok = check_gpu()
    deps_ok = check_dependencies()
    func_ok = test_basic_functionality()
    
    # 总结
    print("\n" + "=" * 60)
    print("环境验证总结:")
    
    if all([py_ok, deps_ok, func_ok]):
        print("🎉 环境配置成功！可以开始大模型微调之旅！")
        
        # 提供下一步建议
        print("\n下一步建议:")
        if gpu_ok:
            print("1. 尝试加载一个预训练模型进行推理测试")
            print("2. 准备你的训练数据集")
            print("3. 开始LoRA微调实验")
        else:
            print("1. 考虑使用云GPU环境获得更好性能")
            print("2. 可以尝试小模型或使用CPU进行实验")
            
    else:
        print("❌ 环境配置存在问题，请检查上述错误信息")
        
        # 提供解决方案
        print("\n解决方案:")
        print("1. 创建新的虚拟环境重新安装")
        print("2. 检查网络连接，使用国内镜像源")
        print("3. 参考文档解决特定包的问题")

if __name__ == "__main__":
    main()