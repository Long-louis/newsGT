import pandas as pd
from collections import defaultdict
import json
import os
from openai import AzureOpenAI
import re

class TruthFinder:
    """
    TruthFinder 算法实现。
    
    用法：
    假设我们有 score_file 文件名
    1、生成实例 tf_system = TruthFinder(scores_filepath=SCORES_FILE, learning_rate=0.2)
    2、信息聚类 category_map,descriptions,clustered_data = tf_system.cluster_facts_with_llm(RAW_NEWS_DATA)
    3、更新信息源评分 + 返回选择的事实版本 fact = tf_system.fit(clustered_data_1, official_sources=None, source_domains=domains_1)

    例子：
    RAW_NEWS_DATA = [
        ('reuters.com', 'OpenAI and AMD announced a strategic partnership.'),
        ('bloomberg.com', 'AMD and OpenAI partner for AI accelerators.'),
        ('rumors.net', 'OpenAI invests $100 Billion in AMD and gets warrants.'),
    ]

    category_map = {
    "0": "Fact_A",
    "1": "Fact_A",
    "2": "Fact_B"
  }

    descriptions = {
    "Fact_A": "OpenAI与AMD建立战略合作伙伴关系",
    "Fact_B": "OpenAI向AMD投资1000亿美元并获认股权证"
  }

    clustered_data = [('reuters.com', 'Fact_A'), ('bloomberg.com', 'Fact_A'), ('rumors.net', 'Fact_B')]

    fact = Fact_A
    """
    
    def __init__(self, 
                 scores_filepath: str = "website_scores.json", 
                 new_source_trust: float = 0.5,
                 learning_rate: float = 0.1,
                 iterations: int = 20, 
                 convergence_threshold: float = 1e-5):
        
        self.iterations = iterations
        self.convergence_threshold = convergence_threshold
        self.global_scores_filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)),scores_filepath)
        self.new_source_trust = new_source_trust
        self.learning_rate = learning_rate
        self.client = AzureOpenAI(
base_url = "https://gpt.yunstorm.com/openai",
api_key='1a9835533bfe5ad7ccd4683e05b281d7',
api_version="2025-04-01-preview"
)

        # --- 核心数据结构 ---
        # 1. 全局的、持久化的评分 (现在是一个嵌套字典)
        #    格式: {"reuters.com": {"score": 0.9, "type": "non-official", "domain": "news"}, ...}
        self.global_source_metadata = self.load_global_scores()
        
        # 2. 本次事件(批处理)的临时评分
        self.batch_website_scores = {}  
        self.fact_confidences = {}
        
        # 3. 索引 (仅在 fit 期间有效)
        self.website_to_facts = defaultdict(set)
        self.fact_to_websites = defaultdict(set)
        
    def load_global_scores(self) -> dict:
        """
        (功能1+5 - 修正版) 从 JSON 文件加载全局元数据。
        - 如果文件不存在，则立即创建一个空的 JSON 文件。
        - 如果文件是旧格式(v1: 只有分数; v2: 分数+类型)，则自动迁移到新格式 (v3: 分数+类型+领域)。
        """
        if os.path.exists(self.global_scores_filepath):
            print(f"[系统] 从 {self.global_scores_filepath} 加载全局评分...")
            try:
                with open(self.global_scores_filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                # --- 自动迁移逻辑 ---
                if not data: # 如果文件是空的
                    return {}
                
                # 检查第一个条目来判断格式
                first_key = next(iter(data))
                first_val = data[first_key]
                
                needs_migration = False
                if isinstance(first_val, (float, int)):
                    # V1 -> V3 迁移 (只有分数)
                    needs_migration = True
                    print("[系统] 检测到 v1 (仅分数) 评分文件，正在自动迁移到 v3 格式...")
                    new_metadata = {}
                    for domain, score in data.items():
                        new_metadata[domain] = {
                            "score": score,
                            "type": "non-official",
                            "domain": "unknown" # 新增
                        }
                    data = new_metadata
                    
                elif isinstance(first_val, dict) and "domain" not in first_val:
                    # V2 -> V3 迁移 (分数+类型)
                    needs_migration = True
                    print("[系统] 检测到 v2 (无领域) 评分文件，正在自动迁移到 v3 格式...")
                    new_metadata = {}
                    for domain, val in data.items():
                        new_metadata[domain] = {
                            "score": val['score'],
                            "type": val['type'],
                            "domain": "unknown" # 新增
                        }
                    data = new_metadata
                
                if needs_migration:
                    # 立即写回新格式，完成迁移
                    try:
                        with open(self.global_scores_filepath, 'w', encoding='utf-8') as f:
                            json.dump(data, f, indent=4)
                        print("[系统] 迁移完成，已保存新格式文件。")
                    except IOError as e:
                        print(f"[错误] 迁移时保存文件失败: {e}")
                
                return data

            except (json.JSONDecodeError, StopIteration):
                print(f"[警告] {self.global_scores_filepath} 文件损坏或为空，将重置为空评分。")
                return {}
        else:
            print(f"[系统] 未找到评分文件。正在立即创建 {self.global_scores_filepath}...")
            try:
                with open(self.global_scores_filepath, 'w', encoding='utf-8') as f:
                    json.dump({}, f) # 写入一个空的 JSON 对象
                print("[系统] 空评分文件创建成功。")
            except IOError as e:
                 print(f"[错误] 无法创建评分文件: {e}")
            return {}

    def save_global_scores(self):
        """
        将更新后的全局元数据保存回 JSON 文件。
        """
        try:
            with open(self.global_scores_filepath, 'w', encoding='utf-8') as f:
                json.dump(self.global_source_metadata, f, indent=4)
            print(f"[系统] 全局评分和元数据已保存到 {self.global_scores_filepath}。")
        except IOError as e:
            print(f"[错误] 无法保存评分文件: {e}")

    def cluster_facts_with_llm(self, raw_data: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """
        【【【 这是您要实现的核心接口 】】】
        
        此函数应调用您的大模型(LLM)，将原始的文章内容
        (在您的例子中是“事实对”) 聚类为离散的“事实类别ID”。
        
        :param raw_data: 原始数据，格式为: [('信源网站', '原始文章内容'), ...]
        :return: 聚类后的数据，格式为: [('信源网站', '事实类别ID'), ...]
        """
        print(f"[接口] 收到 {len(raw_data)} 条原始报道。")
        print("[接口] 正在调用 LLM (模拟) 进行事实聚类...")
        raw_data_1 = [(i, a, b) for i, (a, b) in enumerate(raw_data)]
        complete_prompt = "下面是我提供的json列表，请你完成上述任务：" + str(raw_data_1)
        response = self.client.chat.completions.create(
        messages=[
                    {
                        "role": "system",
                        "content": """ 你是一个严谨、专注细节的“事实核查与新闻聚类分析师”。

我将为你提供一个 JSON 列表。列表中的每个对象都包含一个唯一的 `input_id`、一个 `source_url` (网址) 和一个 `fact_content` (事实片段)。
你需要将这些事实片段聚类到不同的“事实类别”中。

关键规则（必须遵守）：
1.  **语义等价性**：如果两个 `fact_content` 描述的是【完全相同】的核心事件（例如 "战略合作"），它们应属于同一类别。
2.  **事实偏差性**：如果两个 `fact_content` 的核心事件有【实质性不同】（例如 "战略合作" vs "投资1000亿"），它们【必须】被归入不同的类别。重点关注事件的主体、客体与动作。
3.  **不要评判真假**：你的任务只是客观地按“声称的内容”进行分类。`source_url` 仅供参考，不影响聚类。

我将提供一个 JSON 列表，格式如下：
`[{"input_id": "id_1", "source_url": "网址1", "fact_content": "内容1"}, ...]`

## 输出格式（必须严格遵守）：
你可以输出你的思考过程，但是在最后，你必须将输出包裹在一个 Markdown 代码块中 (```json ... ```)：
JSON 内部格式如下：
1.  `"category_map"`: 一个字典。
    * `key`: 原始的 `"input_id"`。
    * `value`: 你分配的“事实类别ID”（例如 "Fact_A", "Fact_B" ...）。
2.  `"category_descriptions"`: 一个字典。
    * `key`: 你创建的“事实类别ID”（例如 "Fact_A"）。
    * `value`: 对该类别核心事实的【简短】、中立的描述。
""",
                    },
                    {"role": "user", "content": complete_prompt},
                ],
        model="o4-mini"
        )
        
        print("[接口] 收到 LLM 响应，正在解析...")

        json_string = None

        llm_response_string = response.choices[0].message.content.strip()
        print(llm_response_string)
        match = re.search(r"```json\s*(\{.*?\})\s*```", llm_response_string, re.DOTALL)
        
        if match:
            json_string = match.group(1)
            print("[接口] 成功使用 Regex 提取 JSON 代码块。")
        else:
            print("[警告] 未找到 ```json 标记。正在尝试备选提取方案...")
            try:
                start_index = llm_response_string.find('{')
                end_index = llm_response_string.rfind('}')
                if start_index != -1 and end_index != -1 and end_index > start_index:
                    json_string = llm_response_string[start_index : end_index + 1]
                    print("[接口] 成功使用“查找 {}”备选方案提取。")
            except Exception:
                pass # 提取失败
        print(json_string)
        try:
            parsed_response = json.loads(json_string)
            category_map = parsed_response.get("category_map", {})
            descriptions = parsed_response.get("category_descriptions", {})
            if descriptions:
                print(f"[接口] LLM 报告了以下事实类别: {descriptions}")
        except json.JSONDecodeError as e:
            print(f"[错误] LLM 返回了无效的 JSON！无法解析。错误: {e}")
            return [(source, "Fact_Unknown_ParseError") for source, _ in raw_data]
        
        clustered_data = []
        for i, (source, content) in enumerate(raw_data):
            
            input_id = str(i)
            
            fact_category = category_map.get(input_id)
            
            if not fact_category:
                print(f"[警告] LLM 响应中缺少对 '{input_id}' ({source}) 的分类。")
                fact_category = "Fact_Unknown_Missing"
            
            clustered_data.append((source, fact_category))

        print("[接口] LLM 响应解析完成，已生成 clustered_data。")
        return category_map,descriptions,clustered_data
    
    
    def fit(self, 
            clustered_data: list[tuple[str, str]], 
            official_sources: set[str] = None,
            source_domains: dict[str, str] = None) -> str | None: # <-- 修改了返回类型
        """
        在聚类后的数据上运行增强版的 TruthFinder 算法。
        
        :param clustered_data: [('信源网站', '事实类别ID'), ...]
        :param official_sources: (功能2) 一个包含“官方”信源名称的集合。
        :param source_domains: (新功能) 一个字典，映射信源到其领域 {'amd.com': 'hardware'}
        :return: (新功能) 本次事件中可信度最高的“事实类别ID” (字符串)，如果无结果则返回 None。
        """
        official_websites = official_sources or set()
        provided_domains = source_domains or {} 
        
        # --- 准备工作：构建索引和网站列表 ---
        self.website_to_facts.clear()
        self.fact_to_websites.clear()
        self.batch_website_scores.clear()
        self.fact_confidences.clear()
        
        all_websites_in_batch = set()
        all_facts_in_batch = set()
        
        for source, fact_category in clustered_data:
            all_websites_in_batch.add(source)
            all_facts_in_batch.add(fact_category)
            self.website_to_facts[source].add(fact_category)
            self.fact_to_websites[fact_category].add(source)

        official_facts = set(f for s, f in clustered_data if s in official_websites)

        # --- 步骤 1: 初始化本次事件的评分 ---
        for w in all_websites_in_batch:
            if w in official_websites:
                self.batch_website_scores[w] = 1.0  
            elif w in self.global_source_metadata:
                self.batch_website_scores[w] = self.global_source_metadata[w]['score'] 
            else:
                self.batch_website_scores[w] = self.new_source_trust 

        # --- 步骤 2: 运行算法：覆盖 或 迭代 ---
        if official_facts:
            # (逻辑同上)
            print("[TruthFinder] 官方信源已发现! 正在以此为基准进行评估...")
            for f in all_facts_in_batch:
                self.fact_confidences[f] = 1.0 if f in official_facts else 0.0
            for w in all_websites_in_batch:
                if w in official_websites:
                    self.batch_website_scores[w] = 1.0
                    continue
                supported = self.website_to_facts[w]
                if not supported:
                    self.batch_website_scores[w] = 0.0
                    continue
                correct_facts = sum(1 for f in supported if f in official_facts)
                incorrect_facts = len(supported) - correct_facts
                event_score = (correct_facts - incorrect_facts) / len(supported)
                self.batch_website_scores[w] = (event_score + 1) / 2
                
        else:
            # (逻辑同上)
            print("[TruthFinder] 未发现官方信源。正在运行标准迭代算法...")
            for i in range(self.iterations):
                for f in all_facts_in_batch:
                    self.fact_confidences[f] = sum(self.batch_website_scores[w] for w in self.fact_to_websites[f])
                old_batch_scores = self.batch_website_scores.copy()
                for w in all_websites_in_batch:
                    supported_facts = self.website_to_facts[w]
                    if supported_facts:
                        self.batch_website_scores[w] = sum(self.fact_confidences[f] for f in supported_facts) / len(supported_facts)
                    else:
                        self.batch_website_scores[w] = 0.0
                sum_s = sum(self.batch_website_scores.values())
                if sum_s > 0:
                    for w in self.batch_website_scores:
                        self.batch_website_scores[w] /= sum_s
                delta = sum(abs(self.batch_website_scores[w] - old_batch_scores[w]) for w in all_websites_in_batch)
                if delta < self.convergence_threshold:
                    print(f"[TruthFinder] 在第 {i+1} 轮迭代后收敛。")
                    break
            if (i + 1) == self.iterations:
                print(f"[TruthFinder] 达到最大迭代次数 {self.iterations}。")

        # --- 步骤 3: 【【【 新增 】】】 确定最终选择的 "事实" ---
        chosen_fact_version = None
        if self.fact_confidences:
            # 找到可信度最高的那个事实类别
            chosen_fact_version = max(self.fact_confidences, key=self.fact_confidences.get)
            print(f"[TruthFinder] 最终选择的事实版本: {chosen_fact_version} (可信度: {self.fact_confidences[chosen_fact_version]:.4f})")
        else:
            print("[TruthFinder] 未能计算事实可信度，无法选择最终版本。")

        # --- 步骤 4: 更新全局评分 (EMA) ---
        print("[系统] 正在更新全局持久化评分...")
        for w in all_websites_in_batch:
            new_event_score = self.batch_website_scores[w]
            default_metadata = {"score": self.new_source_trust, "type": "non-official", "domain": "unknown"}
            old_global_data = self.global_source_metadata.get(w, default_metadata)
            old_global_score = old_global_data['score']
            
            if w in official_websites:
                updated_global_score = 1.0
                updated_type = "official" 
            else:
                updated_global_score = (self.learning_rate * new_event_score) + \
                                       ((1 - self.learning_rate) * old_global_score)
                updated_type = old_global_data['type'] 
            
            updated_domain = provided_domains.get(w, old_global_data['domain'])
            
            self.global_source_metadata[w] = {
                "score": updated_global_score,
                "type": updated_type,
                "domain": updated_domain
            }
            # (为简洁起见，移除了这里的 print)

        # --- 步骤 5: 保存到 JSON ---
        self.save_global_scores()

        # --- 步骤 6: 【【【 修改 】】】 返回最终选择的事实版本 ---
        return chosen_fact_version

    def get_results(self):
        """
        以可读的 Pandas DataFrame 格式返回“本次事件”的结果。
        """
        # (此部分逻辑与上一版相同)
        df_websites = pd.DataFrame(
            self.batch_website_scores.items(),
            columns=['Website', 'Batch_Score']
        ).sort_values(by='Batch_Score', ascending=False).reset_index(drop=True)
        
        df_facts = pd.DataFrame(
            self.fact_confidences.items(),
            columns=['Fact_Category', 'Batch_Confidence']
        ).sort_values(by='Batch_Confidence', ascending=False).reset_index(drop=True)
        
        return df_websites, df_facts
        return df_websites, df_facts
