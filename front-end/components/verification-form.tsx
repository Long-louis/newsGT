"use client";

import type React from "react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Badge } from "@/components/ui/badge";
import {
  Loader2,
  Search,
  CheckCircle2,
  XCircle,
  AlertCircle,
  ExternalLink,
} from "lucide-react";

type KeySource = {
  url: string;
  title: string;
  quote: string;
  tier: string;
};

type MediaCategory = {
  category: string;
  representative_articles: Array<{
    title: string;
    url: string;
    summary: string;
  }>;
  emphasis: string;
  bias_indicators: string[];
};

type EchoChamber = {
  topic: string;
  query: string;
  categories: MediaCategory[];
};

type Claim = {
  claim: string;
  verdict: "supported" | "contradicted" | "unverified";
  confidence: number;
  evidence_summary: string;
  key_sources: KeySource[];
  reasoning: string;
  caveats: string[];
  echo_chamber: EchoChamber | null;
};

type VerificationResult = {
  request_id: string;
  processing_time: number;
  overall_credibility: number;
  claims: Claim[];
};

export default function VerificationForm() {
  const [input, setInput] = useState("");
  const [depth, setDepth] = useState<"quick" | "standard" | "deep">("quick");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<VerificationResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch("http://localhost:8000/api/v1/verify", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          input,
          depth,
        }),
      });

      if (!response.ok) {
        throw new Error(`验证失败: ${response.statusText}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "发生未知错误，请确保后端服务正在运行"
      );
    } finally {
      setLoading(false);
    }
  };

  const getVerdictConfig = (verdict: string) => {
    switch (verdict) {
      case "supported":
        return {
          label: "支持",
          icon: CheckCircle2,
          className:
            "bg-green-500/10 text-green-700 dark:text-green-400 border-green-500/20",
        };
      case "contradicted":
        return {
          label: "矛盾",
          icon: XCircle,
          className:
            "bg-red-500/10 text-red-700 dark:text-red-400 border-red-500/20",
        };
      case "unverified":
        return {
          label: "未验证",
          icon: AlertCircle,
          className:
            "bg-yellow-500/10 text-yellow-700 dark:text-yellow-400 border-yellow-500/20",
        };
      default:
        return {
          label: verdict,
          icon: AlertCircle,
          className: "bg-muted text-muted-foreground",
        };
    }
  };

  const getCredibilityColor = (score: number) => {
    if (score >= 0.7) return "text-green-600 dark:text-green-400";
    if (score >= 0.4) return "text-yellow-600 dark:text-yellow-400";
    return "text-red-600 dark:text-red-400";
  };

  return (
    <div className="space-y-6">
      <Card className="border-border">
        <CardHeader>
          <CardTitle className="text-foreground">输入待验证的新闻</CardTitle>
          <CardDescription className="text-muted-foreground">
            请输入您想要溯源和验证的新闻报道内容
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleSubmit} className="space-y-6">
            <div className="space-y-2">
              <Label htmlFor="input" className="text-foreground">
                新闻内容
              </Label>
              <Textarea
                id="input"
                placeholder="例如：OpenAI投资AMD一千亿美元并获得认股权证"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                className="min-h-32 resize-y bg-background text-foreground"
                required
              />
            </div>

            <div className="space-y-2">
              <Label htmlFor="depth" className="text-foreground">
                验证深度
              </Label>
              <Select
                value={depth}
                onValueChange={(value: "quick" | "standard" | "deep") =>
                  setDepth(value)
                }
              >
                <SelectTrigger
                  id="depth"
                  className="bg-background text-foreground"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="quick">快速验证 (Quick)</SelectItem>
                  <SelectItem value="standard">标准验证 (Standard)</SelectItem>
                  <SelectItem value="deep">深度验证 (Deep)</SelectItem>
                </SelectContent>
              </Select>
              <p className="text-xs text-muted-foreground">
                ① 快速：基础检查 ② 标准：多源核实 ③ 深度：全面分析 +
                媒体偏向分析
              </p>
            </div>

            <Button
              type="submit"
              disabled={loading || !input.trim()}
              className="w-full bg-primary text-primary-foreground hover:bg-primary/90"
            >
              {loading ? (
                <>
                  <Loader2 className="mr-2 size-4 animate-spin" />
                  正在溯源验证中...
                </>
              ) : (
                <>
                  <Search className="mr-2 size-4" />
                  开始溯源验证
                </>
              )}
            </Button>
          </form>
        </CardContent>
      </Card>

      {error && (
        <Card className="border-destructive bg-destructive/10">
          <CardContent className="pt-6">
            <div className="flex items-start gap-3">
              <AlertCircle className="size-5 text-destructive shrink-0 mt-0.5" />
              <div>
                <h3 className="font-semibold text-destructive mb-1">
                  验证出错
                </h3>
                <p className="text-sm text-destructive">{error}</p>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {result && (
        <div className="space-y-6">
          {/* Overall Credibility Score */}
          <Card className="border-border">
            <CardHeader>
              <CardTitle className="text-foreground flex items-center gap-2">
                <span>总体可信度评分</span>
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="flex items-baseline gap-3">
                <span
                  className={`text-5xl font-bold ${getCredibilityColor(
                    result.overall_credibility
                  )}`}
                >
                  {(result.overall_credibility * 100).toFixed(0)}
                </span>
                <span className="text-2xl text-muted-foreground">/ 100</span>
              </div>
              <p className="text-sm text-muted-foreground mt-2">
                处理时间: {result.processing_time.toFixed(2)} 秒
              </p>
            </CardContent>
          </Card>

          {/* Claims Analysis */}
          {result.claims.map((claim, index) => (
            <Card key={index} className="border-border">
              <CardHeader>
                <div className="flex items-start justify-between gap-4">
                  <CardTitle className="text-foreground text-lg flex-1">
                    {claim.claim}
                  </CardTitle>
                  {(() => {
                    const config = getVerdictConfig(claim.verdict);
                    const Icon = config.icon;
                    return (
                      <Badge variant="outline" className={config.className}>
                        <Icon className="size-3 mr-1" />
                        {config.label}
                      </Badge>
                    );
                  })()}
                </div>
                <div className="flex items-center gap-2 text-sm text-muted-foreground">
                  <span>置信度:</span>
                  <span className="font-semibold">
                    {(claim.confidence * 100).toFixed(0)}%
                  </span>
                </div>
              </CardHeader>
              <CardContent className="space-y-6">
                {/* Evidence Summary */}
                <div className="space-y-2">
                  <h4 className="text-sm font-semibold text-foreground">
                    证据摘要
                  </h4>
                  <p className="text-sm text-muted-foreground leading-relaxed">
                    {claim.evidence_summary}
                  </p>
                </div>

                {/* Key Sources */}
                {claim.key_sources && claim.key_sources.length > 0 && (
                  <div className="space-y-3">
                    <h4 className="text-sm font-semibold text-foreground">
                      关键来源
                    </h4>
                    <div className="space-y-2">
                      {claim.key_sources.map((source, idx) => (
                        <div
                          key={idx}
                          className="p-3 rounded-lg bg-muted/50 border border-border hover:bg-muted transition-colors"
                        >
                          <div className="flex items-start justify-between gap-2 mb-2">
                            <a
                              href={source.url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-sm font-medium text-foreground hover:text-primary flex items-center gap-1 group"
                            >
                              {source.title}
                              <ExternalLink className="size-3 opacity-0 group-hover:opacity-100 transition-opacity" />
                            </a>
                            <Badge
                              variant="secondary"
                              className="text-xs shrink-0"
                            >
                              {source.tier}
                            </Badge>
                          </div>
                          {source.quote && (
                            <p className="text-xs text-muted-foreground italic border-l-2 border-border pl-2">
                              "{source.quote}"
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Reasoning */}
                <div className="space-y-2">
                  <h4 className="text-sm font-semibold text-foreground">
                    推理过程
                  </h4>
                  <p className="text-sm text-muted-foreground leading-relaxed">
                    {claim.reasoning}
                  </p>
                </div>

                {/* Caveats */}
                {claim.caveats && claim.caveats.length > 0 && (
                  <div className="space-y-2">
                    <h4 className="text-sm font-semibold text-foreground">
                      注意事项
                    </h4>
                    <ul className="space-y-1">
                      {claim.caveats.map((caveat, idx) => (
                        <li
                          key={idx}
                          className="text-sm text-muted-foreground flex items-start gap-2"
                        >
                          <span className="text-yellow-600 dark:text-yellow-400 mt-0.5">
                            ⚠
                          </span>
                          <span className="leading-relaxed">{caveat}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {/* Echo Chamber Analysis - Extended Feature */}
                {claim.echo_chamber && claim.echo_chamber.categories && (
                  <div className="space-y-3 pt-4 border-t border-border">
                    <h4 className="text-sm font-semibold text-foreground">
                      媒体分类分析
                    </h4>
                    <p className="text-xs text-muted-foreground mb-3">
                      围绕主题 "
                      <span className="font-medium">
                        {claim.echo_chamber.topic}
                      </span>
                      " 的不同媒体报道分析
                    </p>
                    <div className="space-y-4">
                      {claim.echo_chamber.categories.map((category, catIdx) => (
                        <Card key={catIdx} className="border-border bg-card/50">
                          <CardHeader className="pb-3">
                            <CardTitle className="text-base">
                              {category.category}
                            </CardTitle>
                          </CardHeader>
                          <CardContent className="space-y-3">
                            {/* Emphasis */}
                            <div>
                              <h5 className="text-xs font-semibold text-foreground mb-1">
                                报道侧重
                              </h5>
                              <p className="text-sm text-muted-foreground leading-relaxed">
                                {category.emphasis}
                              </p>
                            </div>

                            {/* Bias Indicators */}
                            {category.bias_indicators &&
                              category.bias_indicators.length > 0 && (
                                <div>
                                  <h5 className="text-xs font-semibold text-foreground mb-2">
                                    偏见指标
                                  </h5>
                                  <div className="flex flex-wrap gap-1.5">
                                    {category.bias_indicators.map(
                                      (bias, biasIdx) => (
                                        <Badge
                                          key={biasIdx}
                                          variant="outline"
                                          className="text-xs"
                                        >
                                          {bias}
                                        </Badge>
                                      )
                                    )}
                                  </div>
                                </div>
                              )}

                            {/* Representative Articles */}
                            {category.representative_articles &&
                              category.representative_articles.length > 0 && (
                                <div>
                                  <h5 className="text-xs font-semibold text-foreground mb-2">
                                    代表性文章
                                  </h5>
                                  <div className="space-y-2">
                                    {category.representative_articles
                                      .slice(0, 3)
                                      .map((article, artIdx) => (
                                        <div key={artIdx} className="text-xs">
                                          <a
                                            href={article.url}
                                            target="_blank"
                                            rel="noopener noreferrer"
                                            className="text-foreground hover:text-primary font-medium flex items-center gap-1 group"
                                          >
                                            {article.title}
                                            <ExternalLink className="size-3 opacity-0 group-hover:opacity-100 transition-opacity" />
                                          </a>
                                          {article.summary && (
                                            <p className="text-muted-foreground mt-1">
                                              {article.summary}
                                            </p>
                                          )}
                                        </div>
                                      ))}
                                  </div>
                                </div>
                              )}
                          </CardContent>
                        </Card>
                      ))}
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>
          ))}

          {/* Raw Data - Collapsible */}
          <Card className="border-border">
            <CardContent className="pt-6">
              <details className="group">
                <summary className="text-sm font-medium text-foreground cursor-pointer list-none flex items-center gap-2">
                  <span>查看原始 JSON 数据</span>
                  <svg
                    className="size-4 transition-transform group-open:rotate-180"
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M19 9l-7 7-7-7"
                    />
                  </svg>
                </summary>
                <pre className="mt-3 p-4 rounded-lg bg-muted text-xs overflow-x-auto max-h-96">
                  <code className="text-muted-foreground font-mono">
                    {JSON.stringify(result, null, 2)}
                  </code>
                </pre>
              </details>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
