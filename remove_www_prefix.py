"""移除sources.json中所有域名的www前缀"""

import json
import shutil


def remove_www_prefix(sources_config: dict) -> dict:
    """移除所有域名的www前缀
    
    Args:
        sources_config: sources.json配置字典
        
    Returns:
        更新后的配置字典
    """
    updated_count = 0
    
    for tier_name, tier_config in sources_config.items():
        domains = tier_config.get("domains", [])
        
        for domain_info in domains:
            if isinstance(domain_info, dict):
                domain_url = domain_info.get("url", "")
                # 如果域名以www.开头，移除它
                if domain_url.startswith("www."):
                    domain_info["url"] = domain_url[4:]  # 移除"www."
                    updated_count += 1
                    print(f"  Removed www: {domain_url} -> {domain_info['url']}")
            elif isinstance(domain_info, str):
                # 旧格式字符串
                if domain_info.startswith("www."):
                    print(f"  Warning: Found old format domain {domain_info}, skipping (should be dict format)")
    
    print(f"\n总计移除了 {updated_count} 个域名的www前缀")
    return sources_config


def main():
    """主函数"""
    print("=" * 60)
    print("移除sources.json中所有域名的www前缀")
    print("=" * 60)
    
    # 加载sources.json
    print("\n加载sources.json...")
    with open("src/config/sources.json", "r", encoding="utf-8") as f:
        sources_config = json.load(f)
    
    # 移除www前缀
    print("\n移除www前缀...")
    updated_config = remove_www_prefix(sources_config)
    
    # 备份当前文件
    shutil.copy("src/config/sources.json", "src/config/sources.json.with_www")
    print("\n已备份当前文件到: src/config/sources.json.with_www")
    
    # 保存更新后的配置
    print("保存更新后的配置...")
    with open("src/config/sources.json", "w", encoding="utf-8") as f:
        json.dump(updated_config, f, indent=2, ensure_ascii=False)
    
    print("\n✅ 更新完成！所有www前缀已移除")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 更新失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

