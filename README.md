# Local AI Video Slicer（本地 AI 直播切片工作台）

基于 **Python + Streamlit + FunASR + DeepSeek API + FFmpeg** 的本地短视频切片工作台（macOS 优化），完整复刻商业切片软件的「本地转写 → 候选段落筛选 → 开场钩子试听 → 脚本微调与句内精抠 → 黑屏打字机章节转场 → 一键导出剪映可编辑草稿 / MP4 成片」全流程。

音视频全程留存本地，仅将不含时间戳的极简纯文本索引（`编号|原话`）发送给 DeepSeek 编剧。

---

## 核心功能

- **全本地高精度转写（FunASR）**
  - 使用本地 `paraformer-zh` + `fsmn-vad` + `ct-punc`，支持自定义热词与错词替换表（`glossary.json`）。
  - 超过 90 分钟的超长直播自动分段转写并累加时间戳偏移，自动缓存 `sentences.json` 与 `index.txt`，同一视频多次切片可秒开复用缓存。
  - 自动将碎片化逗号短句合并为完整句，同时保留**字/词级毫秒时间戳**以支持句内精抠。
- **DeepSeek 编剧引擎（双模式 + 4 道红线门禁）**
  - **一键出片（带钩子限制时长）**：按目标时长（30–600s）筛选候选段落 → 生成 3 种风格开场钩子（结论前置 / 反常识 / 悬念留白）并切出原声供试听 → 自动二轮语义去重与上下文衔接修补。
  - **干货提取（不限制时长）**：保持主播原始说话顺序，不造假钩子，按主题提取全部去重干货。
  - **4 道门禁**：口误门禁、关联词与上下文衔接门禁、近义重复门禁、财经合规与去水门禁，严禁篡改原话。
- **发布级精修能力**
  - **AI 句内手术级精抠**：基于字级时间戳精准定位句内重复重启、卡壳吞字与停顿边界语气词（如 `啊 / 嗯 / 呃`），提供删除线对比预览。
  - **句内长停顿自动收紧**：使用 FFmpeg `silencedetect` 将发呆/思考死静音压缩为干脆气口。
  - **克制硬切微推（`100% ↔ 108%`）**：在大跨度跳剪点温和切换景别，缓解单机位抽搐感。
  - **黑屏打字机章节转场**：AI 自动划分主题并生成电影感黑屏逐字打字机转场卡片（可选克制打字机微音效）。
- **无损剪映可编辑草稿 + MP4 双导出**
  - **剪映专业版可编辑草稿（秒出）**：自动将原片与转场打包进草稿 `Resources/`（macOS APFS 零空间克隆，不弹「链接媒体」），并一键同步进剪映草稿箱，附带原生可编辑字幕轨、通用 `.fcpxml` 与 `.srt`。任意切片边缘均可左右拖动无损拉出更多原片或截短。
  - **MP4 直接渲染**：macOS 优先使用 `h264_videotoolbox` 硬件加速，失败自动降级 `libx264`，超 40 段自动分段无损 concat 合并，渲染后自动执行 `ffprobe` 音视频流与 ±1s 时长误差校验，并同步导出对齐 `.srt` 字幕。

---

## 环境要求（macOS）

- macOS（推荐 Apple Silicon）
- Python 3.10 – 3.12
- `ffmpeg` / `ffprobe`（可通过 Homebrew 安装：`brew install ffmpeg`）
- 一个 DeepSeek API Key（[platform.deepseek.com](https://platform.deepseek.com/)）

---

## 快速开始

### 1. 克隆仓库并创建虚拟环境
```bash
git clone https://github.com/coolflyaway-spec/Cici-video-slicer.git
cd Cici-video-slicer

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置 DeepSeek API Key
复制环境变量模板并填入你的 Key：
```bash
cp .env.example .env
```
打开 `.env`，将 `your_key_here` 替换为真实的 DeepSeek API Key（无需加引号）：
```env
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

### 3. 启动工作台
```bash
streamlit run app.py
```
首次启动 Streamlit 若提示输入邮箱，直接按回车跳过即可；首次运行转写时 FunASR 会自动下载本地语音模型（约 1GB），后续使用全部离线加载。

> **使用提示**：切片期间请保持终端窗口打开（可最小化），不要关闭终端。

---

## 使用流程

1. **侧边栏设置**：粘贴本地视频绝对路径（Finder 选中视频按 `⌥ + ⌘ + C` 复制路径）或选择历史转写缓存，选择「一键出片」或「干货提取」，设置主题、目标时长（30–600s）与倍速。
2. **Step 1 勾选候选段落**：查看各段原视频时间区间与核心要点，勾选保留段落。
3. **Step 2 试听开场钩子**（一键出片模式）：并排试听 3 个开场钩子原声，单选最终开头。
4. **Step 3 脚本微调、句内精抠与转场**：
   - 在可换行表格中取消勾选不想要的句子；
   - 点击 **「✂️ AI 句内精抠」** 查看删除线预览；
   - 点击 **「✨ AI 自动生成转场主题」** 自定义黑屏打字机章节转场；
   - 点击 **「✂️ 导出剪映可编辑草稿」**（秒同步进剪映草稿箱，支持拖拉边缘无损还原原片）或 **「🎬 渲染 MP4 预览成片」**。
5. **Step 4 预览与导出**：直接预览 MP4、下载同步 `.srt` 字幕或在剪映专业版微调出片。

---

## 自定义领域词典

编辑 [glossary.json](glossary.json) 即可适配你的垂直领域（不仅限于财经）：
- `hotwords`：传给 FunASR 提升专有名词识别率；
- `replace_map`：转写后自动纠错映射表（支持中英文混合）。

---

## 目录结构

```text
local-slicer/
├── .env.example          # API Key 配置模板
├── requirements.txt      # Python 依赖清单
├── glossary.json         # 领域热词与纠错映射表
├── app.py                # Streamlit 四步交互工作台
├── test_mock.py          # 端到端自动化冒烟测试
├── core/
│   ├── __init__.py
│   ├── asr.py            # 抽音、超长分段、FunASR 字级转写、完整句合并与缓存
│   ├── llm.py            # DeepSeek 编剧引擎（双模式、4门禁、二轮去重、句内精抠、转场生成）
│   ├── editor.py         # FFmpeg 钩子试听、静音收紧、硬切微推、黑屏打字机转场、渲染校验
│   └── jianying.py       # 剪映专业版免重链可编辑草稿 & FCPXML 无损时间轴导出
└── runs/                 # 本地任务缓存目录（已加入 .gitignore，不会上传隐私视频）
```

## 运行冒烟测试
```bash
source .venv/bin/activate
python test_mock.py
```
