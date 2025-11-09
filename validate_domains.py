"""批量验证sources.json中域名的可访问性"""

import json
import time
import asyncio
from typing import Dict, List, Tuple
from urllib.parse import urlparse
import httpx
from loguru import logger


async def try_url(
    url: str,
    timeout: float,
    client: httpx.AsyncClient
) -> Tuple[bool, Dict]:
    """尝试访问URL
    
    Returns:
        (success, result_info) 元组
    """
    start_time = time.time()
    result_info = {
        "status_code": None,
        "error": None,
        "final_url": None,
        "response_time": None,
    }
    
    try:
        response = await client.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
            }
        )
        result_info["status_code"] = response.status_code
        result_info["final_url"] = str(response.url)
        result_info["response_time"] = round(time.time() - start_time, 2)
        success = 200 <= response.status_code < 400
        return (success, result_info)
        
    except httpx.TimeoutException:
        result_info["error"] = "Timeout"
        result_info["response_time"] = round(time.time() - start_time, 2)
        return (False, result_info)
    except httpx.ConnectError:
        result_info["error"] = "Connection error"
        result_info["response_time"] = round(time.time() - start_time, 2)
        return (False, result_info)
    except httpx.HTTPStatusError as e:
        result_info["status_code"] = e.response.status_code
        result_info["error"] = f"HTTP {e.response.status_code}"
        result_info["response_time"] = round(time.time() - start_time, 2)
        return (False, result_info)
    except Exception as e:
        result_info["error"] = str(e)
        result_info["response_time"] = round(time.time() - start_time, 2)
        return (False, result_info)


async def check_domain_availability(
    domain: str,
    timeout: float = 10.0,
    client: httpx.AsyncClient = None,
    try_www: bool = True
) -> Tuple[str, Dict]:
    """检查单个域名的可访问性（支持尝试www前缀）
    
    Args:
        domain: 域名（如 "nature.com"）
        timeout: 超时时间（秒）
        client: httpx异步客户端（可选）
        try_www: 如果原始域名失败，是否尝试www前缀
        
    Returns:
        (domain, result_dict) 元组
    """
    # 构建URL（优先使用https）
    url = f"https://{domain}"
    
    result = {
        "domain": domain,
        "url": url,
        "accessible": False,
        "status_code": None,
        "error": None,
        "final_url": None,
        "response_time": None,
        "tried_www": False,
        "working_url": None,
    }
    
    # 如果没有提供client，创建一个临时的
    if client is None:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as temp_client:
            # 先尝试原始域名
            success, result_info = await try_url(url, timeout, temp_client)
            if success:
                result.update(result_info)
                result["accessible"] = True
                result["working_url"] = url
                return (domain, result)
            
            # 如果失败且需要尝试www，且域名不已经是www开头
            if try_www and not domain.startswith("www."):
                www_domain = f"www.{domain}"
                www_url = f"https://{www_domain}"
                result["tried_www"] = True
                logger.debug(f"  Trying www prefix for {domain}: {www_url}")
                
                success, result_info = await try_url(www_url, timeout, temp_client)
                if success:
                    result.update(result_info)
                    result["accessible"] = True
                    result["working_url"] = www_url
                    result["url"] = www_url  # 更新为可用的URL
                    return (domain, result)
                else:
                    # www也失败，使用原始错误信息
                    result.update(result_info)
                    return (domain, result)
            else:
                # 不尝试www或已经是www，直接返回原始结果
                result.update(result_info)
                return (domain, result)
    else:
        # 先尝试原始域名
        success, result_info = await try_url(url, timeout, client)
        if success:
            result.update(result_info)
            result["accessible"] = True
            result["working_url"] = url
            return (domain, result)
        
        # 如果失败且需要尝试www，且域名不已经是www开头
        if try_www and not domain.startswith("www."):
            www_domain = f"www.{domain}"
            www_url = f"https://{www_domain}"
            result["tried_www"] = True
            logger.debug(f"  Trying www prefix for {domain}: {www_url}")
            
            success, result_info = await try_url(www_url, timeout, client)
            if success:
                result.update(result_info)
                result["accessible"] = True
                result["working_url"] = www_url
                result["url"] = www_url  # 更新为可用的URL
                return (domain, result)
            else:
                # www也失败，使用原始错误信息
                result.update(result_info)
                return (domain, result)
        else:
            # 不尝试www或已经是www，直接返回原始结果
            result.update(result_info)
            return (domain, result)


async def check_all_domains(
    domains: List[str],
    max_concurrent: int = 10,
    delay_between_batches: float = 1.0
) -> Dict[str, Dict]:
    """批量检查域名可访问性
    
    Args:
        domains: 域名列表
        max_concurrent: 最大并发数
        delay_between_batches: 批次间延迟（秒）
        
    Returns:
        {domain: result_dict} 字典
    """
    results = {}
    
    # 创建httpx客户端
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        # 分批处理
        for i in range(0, len(domains), max_concurrent):
            batch = domains[i:i + max_concurrent]
            logger.info(f"Checking batch {i//max_concurrent + 1}/{(len(domains)-1)//max_concurrent + 1}: {len(batch)} domains")
            
            # 并发检查当前批次
            tasks = [check_domain_availability(domain, client=client, try_www=True) for domain in batch]
            batch_results = await asyncio.gather(*tasks)
            
            # 收集结果
            for domain, result in batch_results:
                results[domain] = result
                status = "✓" if result["accessible"] else "✗"
                www_note = " (with www)" if result.get("tried_www") and result["accessible"] else ""
                logger.info(
                    f"  {status} {domain}{www_note}: "
                    f"status={result['status_code']}, "
                    f"time={result['response_time']}s"
                    + (f", error={result['error']}" if result['error'] else "")
                    + (f", working_url={result['working_url']}" if result.get('working_url') else "")
                )
            
            # 批次间延迟
            if i + max_concurrent < len(domains):
                await asyncio.sleep(delay_between_batches)
    
    return results


def extract_domains_from_sources(sources_config: Dict) -> List[str]:
    """从sources.json配置中提取所有域名
    
    Args:
        sources_config: sources.json配置字典
        
    Returns:
        域名列表（去重）
    """
    domains = set()
    
    for tier_name, tier_config in sources_config.items():
        tier_domains = tier_config.get("domains", [])
        for domain_info in tier_domains:
            if isinstance(domain_info, dict):
                domain_url = domain_info.get("url", "")
                if domain_url:
                    domains.add(domain_url)
            elif isinstance(domain_info, str):
                if domain_info:
                    domains.add(domain_info)
    
    return sorted(list(domains))


def generate_report(results: Dict[str, Dict], output_file: str = "domain_validation_report.json"):
    """生成验证报告
    
    Args:
        results: 验证结果字典
        output_file: 输出文件路径
    """
    total = len(results)
    accessible = sum(1 for r in results.values() if r["accessible"])
    failed = total - accessible
    
    # 按状态分类
    by_status = {}
    errors = []
    
    for domain, result in results.items():
        status = result.get("status_code", "error")
        if status not in by_status:
            by_status[status] = []
        by_status[status].append(domain)
        
        if not result["accessible"]:
            errors.append({
                "domain": domain,
                "status_code": result.get("status_code"),
                "error": result.get("error"),
                "response_time": result.get("response_time")
            })
    
    # 生成报告
    report = {
        "summary": {
            "total_domains": total,
            "accessible": accessible,
            "failed": failed,
            "success_rate": round(accessible / total * 100, 2) if total > 0 else 0
        },
        "by_status": {str(k): v for k, v in by_status.items()},
        "errors": errors,
        "detailed_results": results
    }
    
    # 保存报告
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # 打印摘要
    print("\n" + "=" * 60)
    print("域名验证报告")
    print("=" * 60)
    print(f"\n总计: {total} 个域名")
    print(f"可访问: {accessible} ({accessible/total*100:.1f}%)")
    print(f"失败: {failed} ({failed/total*100:.1f}%)")
    
    print(f"\n按状态码分类:")
    for status, domains in sorted(by_status.items(), key=lambda x: len(x[1]), reverse=True):
        print(f"  {status}: {len(domains)} 个域名")
    
    if errors:
        print(f"\n失败的域名 (前20个):")
        for error in errors[:20]:
            print(f"  ✗ {error['domain']}: {error.get('error', 'Unknown error')}")
        if len(errors) > 20:
            print(f"  ... 还有 {len(errors) - 20} 个失败的域名")
    
    print(f"\n详细报告已保存到: {output_file}")
    print("=" * 60)
    
    return report


async def main():
    """主函数"""
    print("=" * 60)
    print("开始验证sources.json中的域名可访问性")
    print("=" * 60)
    
    # 加载sources.json
    print("\n加载sources.json...")
    with open("src/config/sources.json", "r", encoding="utf-8") as f:
        sources_config = json.load(f)
    
    # 提取域名
    print("提取域名...")
    domains = extract_domains_from_sources(sources_config)
    print(f"找到 {len(domains)} 个唯一域名")
    
    # 验证域名
    print(f"\n开始验证域名（并发数: 10，超时: 10秒）...")
    results = await check_all_domains(domains, max_concurrent=10, delay_between_batches=1.0)
    
    # 生成报告
    report = generate_report(results)
    
    # 返回结果
    return report["summary"]["success_rate"] >= 80  # 至少80%可访问才算通过


if __name__ == "__main__":
    try:
        success = asyncio.run(main())
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n用户中断")
        exit(1)
    except Exception as e:
        logger.error(f"验证过程出错: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

