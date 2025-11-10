import VerificationForm from "@/components/verification-form"

export default function HomePage() {
  return (
    <div className="min-h-screen bg-background">
      <header className="border-b border-border">
        <div className="container mx-auto px-4 py-4 flex items-center justify-between max-w-7xl">
          <div className="flex items-center gap-3">
            <div className="size-10 rounded-lg bg-primary flex items-center justify-center">
              <svg
                xmlns="http://www.w3.org/2000/svg"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="size-6 text-primary-foreground"
              >
                <path d="M4 11a9 9 0 0 1 9 9" />
                <path d="M4 4a16 16 0 0 1 16 16" />
                <circle cx="5" cy="19" r="1" />
              </svg>
            </div>
            <div>
              <h1 className="text-xl font-bold text-foreground">重大新闻溯源系统</h1>
              <p className="text-xs text-muted-foreground">News Source Tracing & Credibility Analysis</p>
            </div>
          </div>
        </div>
      </header>

      <main className="container mx-auto px-4 py-8 max-w-7xl">
        <div className="mb-8 text-center">
          <h2 className="text-3xl font-bold mb-3 text-balance text-foreground">AI 驱动的新闻真实性溯源与分析</h2>
          <p className="text-base text-muted-foreground max-w-3xl mx-auto text-pretty leading-relaxed">
            输入任何新闻报道，系统将自动溯源查找最原始的真实报道，对比分析可信度，并揭示不同媒体类型的报道偏向
          </p>
        </div>

        <VerificationForm />
      </main>
    </div>
  )
}
