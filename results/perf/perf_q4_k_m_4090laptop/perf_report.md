```
================================================================
MiniCPM-o 双工可行性报告
================================================================
LLM           : /mnt/c/livex_minicpm/models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf
Vision backend: metal   use_tts: True   media_type: 2
n_threads     : -1   采样率: 24000Hz
进帧间隔(基准): 1000 ms

帧数: 36  (SPEAK 10 / LISTEN 26)

[1] LLM 判定延迟 (push -> LISTEN/SPEAK, ms_total)
    P50 212.7ms | P95 311.4ms | max 458.7ms | avg decode 227.4ms
    判据: P95(311.4ms) < 进帧间隔(1000ms)  => PASS

[匹配] SPEAK 轮 <-> 音频轮 (按时间戳，非下标对齐)
    SPEAK 轮: 4 | 音频轮: 4 | 匹配成功: 4

[2] 首响延迟
    e2e  = SPEAK 首帧 push -> 该轮首 wav（硬判据）
    tts  = SPEAK 首帧 t_done(LLM完成) -> 首 wav（仅展示）
    speak#0/audio#0: e2e 869ms | tts 572ms (push@5000 done@5297 wav@5869)
    speak#1/audio#1: e2e 571ms | tts 307ms (push@9010 done@9274 wav@9581)
    speak#2/audio#2: e2e 580ms | tts 308ms (push@16001 done@16273 wav@16580)
    speak#3/audio#3: e2e 671ms | tts 433ms (push@29005 done@29243 wav@29676)
    e2e P50 625ms | P95 839ms
    tts P50 370ms | P95 551ms
    判据: 首响 e2e P95 < 进帧间隔(1000ms) => PASS

[3] 音频 RTF
    TTS RTF = (末 wav - LLM t_done) / 音频时长  （硬判据，需 < 1.0）
    e2e RTF = (末 wav - 首帧 push) / 音频时长  （仅展示，含 LLM 等待）
    speak#0/audio#0: 音频 3.24s | TTS wall 2.56s RTF 0.79 | e2e wall 2.86s RTF 0.88
    speak#1/audio#1: 音频 1.64s | TTS wall 1.19s RTF 0.73 | e2e wall 1.46s RTF 0.89
    speak#2/audio#2: 音频 1.40s | TTS wall 1.10s RTF 0.79 | e2e wall 1.37s RTF 0.98
    speak#3/audio#3: 音频 2.60s | TTS wall 2.26s RTF 0.87 | e2e wall 2.50s RTF 0.96
    平均 TTS RTF: 0.79 | 平均 e2e RTF: 0.93
    判据: 平均 TTS RTF < 1.0 => PASS

[4] 单个 wav chunk 时长分布 (验证「一帧!=1s音频」)
    chunk 数: 11 | 总音频 8.88s
    时长 min 0.40s | P50 1.00s | max 1.00s
    轮末 (is_final) 时长: ['0.40s', '0.64s', '0.40s', '0.60s']
    说明: 满窗 chunk ≈1.0s，轮末 remainder 在 (0,1.0]s；单帧产出的音频量取决于该帧说了多少字。

================================================================
  [PASS] LLM 判定实时性 (P95<间隔)
  [PASS] 首响 e2e (<间隔)
  [PASS] TTS RTF (<1.0)
----------------------------------------------------------------
  最终判定: 该机器可支撑双工
================================================================
```
