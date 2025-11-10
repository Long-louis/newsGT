# 前后端连接指南

## 概述
本文档说明如何将 Next.js 前端与 Python FastAPI 后端连接。

## 当前配置

前端代码已配置为调用：
- **API 端点**: `http://localhost:8000/api/v1/verify`
- **方法**: POST
- **请求头**: `Content-Type: application/json`

## 连接步骤

### 1. 启动后端服务

确保你的 FastAPI 后端正在运行：

\`\`\`bash
# 在后端项目目录中
uvicorn main:app --reload --host 0.0.0.0 --port 8000
\`\`\`

### 2. 配置 CORS（重要！）

在你的 FastAPI 应用中添加 CORS 中间件，允许前端访问：

\`\`\`python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js 默认端口
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
\`\`\`

### 3. 启动前端服务

\`\`\`bash
# 在前端项目目录中
npm run dev
# 或
pnpm dev
# 或
yarn dev
\`\`\`

前端将在 `http://localhost:3000` 运行

## 生产环境配置

### 方案一：使用环境变量

1. 创建 `.env.local` 文件：

\`\`\`bash
NEXT_PUBLIC_API_URL=http://localhost:8000
\`\`\`

2. 修改 `components/verification-form.tsx` 中的 API 调用：

\`\`\`typescript
const response = await fetch(\`\${process.env.NEXT_PUBLIC_API_URL}/api/v1/verify\`, {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  body: JSON.stringify({ input, depth }),
})
\`\`\`

### 方案二：使用 Next.js API 路由（推荐用于生产）

创建 `app/api/verify/route.ts`：

\`\`\`typescript
import { NextRequest, NextResponse } from 'next/server'

export async function POST(request: NextRequest) {
  const body = await request.json()
  
  const response = await fetch('http://localhost:8000/api/v1/verify', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
  })
  
  const data = await response.json()
  return NextResponse.json(data)
}
\`\`\`

然后修改前端调用为：

\`\`\`typescript
const response = await fetch('/api/verify', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({ input, depth }),
})
\`\`\`

**优势**：
- 避免浏览器 CORS 问题
- 隐藏后端 API 地址
- 可以在服务端添加额外的验证和处理

## 测试连接

1. 打开浏览器访问 `http://localhost:3000`
2. 输入新闻内容，例如："OpenAI投资AMD一千亿美元并获得认股权证"
3. 选择验证深度，点击"开始溯源验证"
4. 检查浏览器控制台（F12）查看网络请求

## 常见问题

### 问题 1：CORS 错误
**错误**: `Access to fetch at 'http://localhost:8000/api/v1/verify' from origin 'http://localhost:3000' has been blocked by CORS policy`

**解决**: 在 FastAPI 中添加 CORS 中间件（见上文步骤 2）

### 问题 2：连接被拒绝
**错误**: `Failed to fetch` 或 `Connection refused`

**解决**: 确保后端服务正在运行，检查端口号是否正确

### 问题 3：请求超时
**解决**: 深度验证可能需要较长时间，可以考虑：
- 增加前端超时设置
- 在后端实现异步处理
- 添加 WebSocket 实时更新进度

## 部署建议

- **前端**: 部署到 Vercel（最简单）
- **后端**: 部署到云服务器（AWS, GCP, Azure）或 Railway
- **配置**: 使用环境变量管理不同环境的 API 地址
