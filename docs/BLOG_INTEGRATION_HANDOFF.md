# REMUS-JAX 交互式遥测看板 & 博客文章接入交付文档

> **受众**：负责博客站点（Astro / Next.js / Hexo / Hugo / VitePress / Cloudflare Pages / Vercel / GitHub Pages 等）的 AI 工程师或开发者。
> **上游源仓库**：`https://github.com/daihuiao/remus-jax`（公开仓库，`main` 分支）

---

## 1. 交付物清单（全部已在源仓库就绪）

| 资源类型 | 源仓库相对路径 | 说明 | 体积 |
| --- | --- | --- | ---: |
| **前端交互看板源码** | `web/` | React 19 + TypeScript + Vite 7 + HTML5 Canvas，纯静态构建，**零后端依赖** | ~90 KB 源码 |
| **预构建静态产物** | 构建自 `web/` → `web/dist/` | `base: './'` 相对路径构建，可直接部署至任意子目录 | JS `261 KB` + CSS `19 KB` |
| **全量实验遥测数据** | `web/public/data/dashboard_data.json` | 含 8 个场景轨迹、LBM 卡门涡街流场、16 束声纳、SAC 对决、帕累托与压测 | `20 MB` 原文 / **`5.84 MB` gzip** |
| **博客正文 Markdown** | `docs/blog_post.md` | 可直接迁移为博客文章，含公式与全部实测结论 | ~9 KB |
| **博客配图（300 DPI PNG）** | `docs/images/dashboard_preview.png` + `docs/paper/figures/fig1..5_*.png` | 看板实拍图 + 5 组高清实测数据图 | ~2.1 MB 合计 |
| **完整 14 页论文级 PDF** | `docs/paper/remus_jax_technical_report.pdf` | 可挂作文章“下载完整 PDF 技术报告”附件 | `1.2 MB` |

---

## 2. 一键构建纯静态看板产物

前端完全独立，不需要 Python 或 JAX 环境，仅需 Node.js 18+：

```bash
git clone --depth 1 https://github.com/daihuiao/remus-jax.git
cd remus-jax/web
npm ci            # 或 npm install
npm run build     # 执行 tsc --noEmit && vite build，输出至 web/dist/
```

构建后 `web/dist/` 结构如下（**全部为相对路径 `./`，不绑定根域名**）：

```text
web/dist/
├── index.html                        # 580 B
├── mark.svg                          # 557 B
├── assets/
│   ├── index-<hash>.js               # ~262 KB (~91 KB gzip)
│   └── index-<hash>.css              # ~20 KB (~6 KB gzip)
└── data/
    └── dashboard_data.json           # ~20 MB (~5.84 MB gzip)
```

---

## 3. 推荐的两种博客接入方案

### 方案 A（推荐）：同站子目录静态托管 + 文章内嵌 `<iframe>` / 全屏入口

1. 将 `web/dist/` 完整复制到博客的静态资源目录，例如：
   - Next.js / Astro / VitePress / Nuxt：`public/demos/remus-jax/`
   - Hexo / Hugo：`source/demos/remus-jax/` 或 `static/demos/remus-jax/`
2. 即可直接通过 `https://<你的博客域名>/demos/remus-jax/` 全屏访问完整工作台。
3. **强烈建议针对 20 MB 数据文件做以下优化之一**（避免拖慢博客仓库或触发静态平台单文件体积上限）：
   - **优先（支持透明 gzip 的 CDN / Vercel / Cloudflare Pages）**：Cloudflare Pages / Vercel / GitHub Pages 均会自动对 `.json` 启用 gzip/Brotli 传输压缩（实际网络传输仅 **5.84 MB**）。注意 Cloudflare Pages 单文件上限 25 MiB（20 MB 可直接过，但建议留余量）。
   - **更轻量的 `.json.gz` 方案（强烈推荐给 Git 托管型博客）**：前端 `web/src/main.tsx` **已原生支持 `.json.gz` 浏览器端流式解压**（基于 Web 标准 `DecompressionStream('gzip')`）！
     ```bash
     gzip -9 -k web/dist/data/dashboard_data.json
     rm web/dist/data/dashboard_data.json
     # 现在只需把 5.84 MB 的 dashboard_data.json.gz 放进目录或对象存储 (R2 / OSS / jsDelivr)!
     ```
     然后访问时加查询参数：`?data=./data/dashboard_data.json.gz`（或外部 CORS 允许的 CDN URL，如 `?data=https://cdn.example.com/remus-jax/dashboard_data.json.gz`）。

### 方案 B：使用 GitHub Pages 独立托管看板，博客文章直接外链或 `<iframe>` 嵌入

如果不想把 5.84 MB 数据放进博客仓库，可在 `daihuiao/remus-jax` 仓库添加 GitHub Actions（构建 `web/` 发布到 `https://daihuiao.github.io/remus-jax/`），博客文章里直接放全屏按钮 + `<iframe>` 嵌入即可。

---

## 4. URL 查询参数契约（方便博客精准定格到不同章节演示）

看板已内置以下 URL 参数（全部可选，缺省时加载默认首页）：

| 参数 | 取值说明 | 示例 |
| --- | --- | --- |
| `tab` | `0` 涡街回放、`1` 训练与消融、`2` JAX 并行基准、`3` 6-DOF 遥测深析、`4` 2024 旧工程审计 | `?tab=1` |
| `scene` | 仅对 `tab=0` 生效，指定默认场景键名：`steady_karman`、`unsteady_karman`、`no_current`、`domain_rand`、`physics_v2_matched`、`physics_v2_fossen`、`sonar_docking_3d`、`pomdp_blind_current` | `?tab=0&scene=sonar_docking_3d` |
| `data` | 自定义数据源 URL（支持 `.json` 或 `.json.gz`；跨域 URL 需服务端开启 `Access-Control-Allow-Origin: *`） | `?data=./data/dashboard_data.json.gz` |

### 博客文章内嵌 `<iframe>` 代码片段（可直接复制使用）

```html
<!-- 嵌入 16 束三维声纳多柱对接交互回放 -->
<div style="position:relative;width:100%;border-radius:12px;overflow:hidden;border:1px solid rgba(56,189,248,0.22);background:#050b14;">
  <iframe
    src="/demos/remus-jax/?tab=0&scene=sonar_docking_3d"
    title="REMUS-JAX 三维声纳对接交互回放"
    loading="lazy"
    style="display:block;width:100%;height:760px;border:0;"
    allow="fullscreen"
  ></iframe>
</div>
<p style="text-align:right;font-size:13px;opacity:0.8;margin-top:6px;">
  <a href="/demos/remus-jax/" target="_blank" rel="noopener">↗ 全屏打开完整 REMUS-JAX 遥测工作台（含 8 场景、SAC 对决与帕累托前沿）</a>
</p>
```

---

## 5. 博客 AI 集成检查清单（防踩坑要点）

1. **CSS / 样式零污染**：若用 `<iframe>` 嵌入，看板自带深海主题（`#050b14`）与自适应响应式布局（支持桌面 1740px 至移动端 320px），完全隔离于博客自身亮/暗主题样式，**切勿**直接把 `web/src/style.css` 混入博客全局样式表（`style.css` 定义了全局 `body` 与 `:root` 变量）。
2. **懒加载必开**：`<iframe>` 务必加 `loading="lazy"`，避免读者刚打开博客首页就立刻拉取 5.84 MB 数据文件；或在卡片中先放一张静态预览图（`docs/images/dashboard_preview.png`）+ “点击启动交互仿真”按钮，点击后再挂载 `<iframe>`（体验最佳！）。
3. **文章正文与图片路径迁移**：
   - 正文源稿在 `docs/blog_post.md`（使用标准 Markdown + KaTeX LaTeX 数学公式 `$...$` / `$$...$$`）。
   - 迁移时将正文里的相对图片链接（`images/dashboard_preview.png` 与 `paper/figures/fig1..5_*.png`）对应复制到博客图床或文章资源目录并替换路径。
   - 若博客启用了 KaTeX / MathJax，注意正文公式中已遵循标准 `\boldsymbol` / `\text` 语法；若解析器不支持 `\boldsymbol`，可批量替换为 `\mathbf`。
4. **验证验收标准**：
   - 打开 `/demos/remus-jax/`，浏览器 DevTools Console **0 报错**，右上角绿点显示 **`实验数据已载入`**；
   - 切换场景下拉菜单能看到全部 **8 个场景**，切到 `三维声纳对接` 并拖动时间轴到约 120 步时，画布清晰显示 3 个圆柱障碍物与发光 16 束声纳射线；
   - 切到 `训练与消融复盘`，确认物理 v1/v2 误差图、SAC vs PPO 样本效率双图、帕累托前沿图与明细表均正常渲染；
   - 点击浏览器窗口窄屏（<720px）确认无横向滚动条溢出。
