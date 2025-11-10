"""Domain Selector: 智能域名选择器，基于LLM推荐选择最相关的域名"""

import json
from typing import List, Dict, Any, Optional
from loguru import logger
from langchain_openai import AzureChatOpenAI


class DomainSelector:
    """基于LLM的智能域名选择器
    
    根据claim内容和关键要素，使用LLM分析推荐最相关的信息源类别，
    然后映射到具体域名并按tier优先级排序返回。
    """
    
    def __init__(self, llm: AzureChatOpenAI, sources_config: Dict[str, Any]):
        """初始化域名选择器
        
        Args:
            llm: Azure OpenAI LLM实例
            sources_config: sources.json配置字典
        """
        self.llm = llm
        self.sources_config = sources_config
        
        # 构建类别到域名的映射
        self.category_to_domains = self._build_category_mapping()
        
        # 构建域名到tier的映射（用于排序）
        self.domain_to_tier = self._build_domain_to_tier_mapping()
        
        logger.info(
            "DomainSelector initialized with {} categories, {} total domains",
            len(self.category_to_domains),
            sum(len(domains) for domains in self.category_to_domains.values())
        )
    
    def select_domains(
        self,
        claim: str,
        key_elements: Dict[str, str],
        max_domains: int = 50,
        thread_id: Optional[str] = None,
        category_hints: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """基于LLM推荐选择最相关的域名
        
        Args:
            claim: 要验证的声明
            key_elements: 从claim中提取的关键要素
            max_domains: 最多返回的域名数量
            thread_id: 线程ID（用于日志追踪）
            
        Returns:
            选中的域名列表（按tier优先级排序）
        """
        thread_label = f"[thread_id={thread_id}]" if thread_id else ""
        
        logger.bind(component="domain_selector", thread_id=thread_id or "na").info(
            "{} Starting domain selection for claim",
            thread_label
        )
        
        try:
            # Step 1: LLM推荐类别
            categories = self._extract_hint_categories(key_elements, category_hints)
            category_source = "hint" if categories else "llm"
            if not categories:
                categories = self._llm_recommend_categories(claim, key_elements, thread_id)
            else:
                logger.bind(component="domain_selector", thread_id=thread_id or "na").info(
                    "{} Using pre-extracted categories: {}",
                    thread_label,
                    categories,
                )
            
            logger.bind(component="domain_selector", thread_id=thread_id or "na").info(
                "{} Selected categories (source={}): {}",
                thread_label,
                category_source,
                categories,
            )
            
            # Step 2: 映射类别到域名
            candidate_domains = self._map_categories_to_domains(categories)
            
            logger.bind(component="domain_selector", thread_id=thread_id or "na").info(
                "{} Mapped to {} candidate domains",
                thread_label,
                len(candidate_domains)
            )
            
            # Step 3: 按tier优先级排序
            sorted_domains = self._sort_by_tier(candidate_domains)
            
            # Step 4: 返回Top-K
            selected = sorted_domains[:max_domains]
            
            logger.bind(component="domain_selector", thread_id=thread_id or "na").info(
                "{} Selected {} domains (top {} by tier priority)",
                thread_label,
                len(selected),
                max_domains
            )
            
            return selected
            
        except Exception as e:
            logger.bind(component="domain_selector", thread_id=thread_id or "na").error(
                "{} Error in domain selection: {}, using fallback",
                thread_label,
                str(e)
            )
            # 兜底策略：返回tier1+tier2全部域名
            return self._fallback_domains()[:max_domains]

    def _extract_hint_categories(
        self,
        key_elements: Dict[str, str],
        category_hints: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Collect pre-extracted categories from claim/key elements."""
        candidates: List[str] = []
        for source in (category_hints, key_elements.get("domain_categories")):
            if not isinstance(source, dict):
                continue
            for field in ("topics", "regions"):
                values = source.get(field)
                if isinstance(values, str):
                    values = [values]
                if isinstance(values, list):
                    for item in values:
                        if isinstance(item, str):
                            normalized = item.strip()
                            if normalized and normalized not in candidates:
                                candidates.append(normalized)
        return candidates
    
    def _llm_recommend_categories(
        self,
        claim: str,
        key_elements: Dict[str, str],
        thread_id: Optional[str] = None
    ) -> List[str]:
        """使用LLM推荐相关类别
        
        Args:
            claim: 要验证的声明
            key_elements: 关键要素字典
            thread_id: 线程ID
            
        Returns:
            推荐的类别列表
        """
        from src.config.prompts import get_domain_selector_prompt
        
        # 生成prompt
        prompt = get_domain_selector_prompt(claim, key_elements)
        
        logger.bind(component="domain_selector", thread_id=thread_id or "na").debug(
            "Domain selector LLM prompt (length={}): {}",
            len(prompt),
            prompt if len(prompt) <= 2000 else f"{prompt[:1000]}...\n[... {len(prompt) - 2000} characters omitted ...]\n...{prompt[-1000:]}"
        )
        
        # 调用LLM
        llm = self.llm.with_config(metadata={"thread_id": thread_id}) if thread_id else self.llm
        response = llm.invoke(prompt)
        
        logger.bind(component="domain_selector", thread_id=thread_id or "na").debug(
            "Domain selector LLM response: {}",
            response.content[:500]
        )
        
        # 解析JSON响应
        try:
            content = response.content.strip()
            
            # 处理markdown代码块
            if content.startswith("```"):
                lines = content.split("\n")
                # 移除第一行和最后一行的```
                content = "\n".join(lines[1:-1]) if len(lines) > 2 else content
            
            result = json.loads(content)
            categories = result.get("categories", [])
            reasoning = result.get("reasoning", "")
            
            logger.bind(component="domain_selector", thread_id=thread_id or "na").info(
                "LLM reasoning: {}",
                reasoning
            )
            
            return categories
            
        except json.JSONDecodeError as e:
            logger.bind(component="domain_selector", thread_id=thread_id or "na").warning(
                "Failed to parse LLM response as JSON: {}, using fallback",
                str(e)
            )
            # 兜底：根据key_elements推断基本类别
            return self._fallback_categories(key_elements)
    
    def _build_category_mapping(self) -> Dict[str, List[str]]:
        """构建类别到域名的映射
        
        Returns:
            {category: [domain1, domain2, ...]}
        """
        category_mapping = {}
        
        # 遍历所有tier
        for tier_name, tier_config in self.sources_config.items():
            domains = tier_config.get("domains", [])
            
            for domain_info in domains:
                # 新格式：domain_info是字典
                if isinstance(domain_info, dict):
                    domain_url = domain_info.get("url", "")
                    categories = domain_info.get("categories", [])
                    
                    # 为每个类别添加该域名
                    for category in categories:
                        if category not in category_mapping:
                            category_mapping[category] = []
                        if domain_url not in category_mapping[category]:
                            category_mapping[category].append(domain_url)
                # 旧格式：domain_info是字符串（兼容）
                elif isinstance(domain_info, str):
                    # 无分类信息，跳过
                    pass
        
        return category_mapping
    
    def _build_domain_to_tier_mapping(self) -> Dict[str, tuple]:
        """构建域名到tier的映射（用于排序）
        
        Returns:
            {domain: (tier_name, tier_score, tier_index)}
        """
        domain_to_tier = {}
        
        # tier排序优先级
        tier_order = {
            "academic_top": 0,
            "official": 1,
            "news_wire": 2,
            "mainstream": 3,
            "provincial_media": 4,
            "academic_general": 5,
            "specialized": 6
        }
        
        for tier_name, tier_config in self.sources_config.items():
            tier_score = tier_config.get("score", 0.5)
            tier_index = tier_order.get(tier_name, 99)
            
            domains = tier_config.get("domains", [])
            for domain_info in domains:
                if isinstance(domain_info, dict):
                    domain_url = domain_info.get("url", "")
                    domain_to_tier[domain_url] = (tier_name, tier_score, tier_index)
                elif isinstance(domain_info, str):
                    domain_to_tier[domain_info] = (tier_name, tier_score, tier_index)
        
        return domain_to_tier
    
    def _map_categories_to_domains(self, categories: List[str]) -> List[str]:
        """将类别列表映射到域名列表
        
        Args:
            categories: 类别列表
            
        Returns:
            域名列表（可能有重复）
        """
        domains = []
        
        for category in categories:
            category_domains = self.category_to_domains.get(category, [])
            domains.extend(category_domains)
        
        # 去重但保持顺序
        seen = set()
        unique_domains = []
        for domain in domains:
            if domain not in seen:
                seen.add(domain)
                unique_domains.append(domain)
        
        return unique_domains
    
    def _sort_by_tier(self, domains: List[str]) -> List[str]:
        """按tier优先级排序域名
        
        优先级：tierS > tier1 > tier2 > tier3 > tier4 > tier5
        
        Args:
            domains: 域名列表
            
        Returns:
            排序后的域名列表
        """
        def get_sort_key(domain: str):
            """获取排序键：(tier_index, -tier_score)
            tier_index越小越优先，同tier内score越高越优先
            """
            if domain in self.domain_to_tier:
                tier_name, tier_score, tier_index = self.domain_to_tier[domain]
                return (tier_index, -tier_score)
            else:
                # 未知域名放最后
                return (999, 0)
        
        return sorted(domains, key=get_sort_key)
    
    def _fallback_categories(self, key_elements: Dict[str, str]) -> List[str]:
        """兜底：根据key_elements推断基本类别
        
        Args:
            key_elements: 关键要素字典
            
        Returns:
            推断的类别列表
        """
        categories = []
        
        source_type = key_elements.get("source_type", "")
        
        # 根据source_type推断
        if source_type == "official":
            categories.extend(["official", "news_wire"])
        elif source_type == "financial":
            categories.extend(["finance", "official", "news_wire"])
        elif source_type == "academic":
            categories.extend(["academic", "science"])
        else:
            # 默认：通讯社和官方源
            categories.extend(["news_wire", "official", "mainstream"])
        
        logger.bind(component="domain_selector").info(
            "Using fallback categories: {}",
            categories
        )
        
        return categories
    
    def _fallback_domains(self) -> List[str]:
        """兜底：返回高tier全部域名
        
        Returns:
            academic_top、official和news_wire的所有域名
        """
        domains = []
        
        # 返回最高优先级tier的所有域名
        for tier_name in ["academic_top", "official", "news_wire"]:
            if tier_name in self.sources_config:
                tier_domains = self.sources_config[tier_name].get("domains", [])
                for domain_info in tier_domains:
                    if isinstance(domain_info, dict):
                        domains.append(domain_info.get("url", ""))
                    elif isinstance(domain_info, str):
                        domains.append(domain_info)
        
        logger.bind(component="domain_selector").warning(
            "Using fallback domains: {} domains from academic_top+official+news_wire",
            len(domains)
        )
        
        return domains


def create_domain_selector(
    llm: AzureChatOpenAI,
    sources_config: Dict[str, Any]
) -> DomainSelector:
    """工厂函数：创建DomainSelector实例
    
    Args:
        llm: Azure OpenAI LLM实例
        sources_config: sources.json配置字典
        
    Returns:
        DomainSelector实例
    """
    return DomainSelector(llm, sources_config)

