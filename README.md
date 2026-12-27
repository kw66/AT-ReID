# AT-ReID （IJCAI2025 Oral）

Official repository for **[Towards Anytime Retrieval: A Benchmark for Anytime Person Re-Identification](https://arxiv.org/abs/2509.16635)**.

## 🧭 Navigation

<table width="100%">
  <tr>
    <th align="center" width="23%" nowrap>🎯 任务</th>
    <th align="center" width="23%" nowrap>🗂️ 数据集</th>
    <th align="center" width="23%" nowrap>🧠 方法</th>
    <th align="center" width="31%" nowrap>🖼️ 科研绘图</th>
  </tr>
  <tr>
    <td align="center" nowrap><a href="#at-reid-task">📍 仓库内概览</a></td>
    <td align="center" nowrap><a href="#at-ustc-dataset">📍 仓库内概览</a></td>
    <td align="center" nowrap><a href="#method-navigation">📍 仓库内导航</a></td>
    <td align="center" nowrap><a href="https://github.com/kw66/research-figures">🎨 画图PPT</a></td>
  </tr>
  <tr>
    <td align="center" nowrap><a href="https://zhuanlan.zhihu.com/p/1944895842541605129">📘 知乎介绍</a></td>
    <td align="center" nowrap><a href="https://zhuanlan.zhihu.com/p/1946682409371304382">📘 知乎介绍</a></td>
    <td align="center" nowrap><a href="https://zhuanlan.zhihu.com/p/1947080865181078424">📘 知乎介绍</a></td>
    <td align="center" nowrap><a href="https://kw66.github.io/">🏠 作者主页</a></td>
  </tr>
</table>

## 🎯 AT-ReID Task

AT-ReID is a benchmark for **anytime person re-identification**, which aims to retrieve a person at any time, including both daytime and nighttime, ranging from short-term to long-term.

Based on the timestamps of query and gallery images, AT-ReID can be categorized into six scenarios: daytime short-term (DT-ST), daytime long-term (DT-LT), nighttime short-term (NT-ST), nighttime long-term (NT-LT), all-day short-term (AD-ST), and all-day long-term (AD-LT).

<p align="center">
  <img src="./fig1.png" style="width:90%; display: block; margin-left: auto; margin-right: auto;">
</p>

## 🗂️ AT-USTC Dataset

The AT-USTC dataset is constructed to support investigations in AT-ReID. Compared with existing datasets, AT-USTC stands out for its long collection period and the inclusion of both RGB and IR camera footage.

Our data collection spans **21 months**, and **270 volunteers** were photographed on average **29.1 times** across different dates or scenes, leading to rich intra-identity diversity in scene, clothing, and modality. The dataset covers **13 dates** and **16 scenes**, and all data were collected with volunteer consent.

<p align="center">
  <img src="./fig2.png" style="width:90%; display: block; margin-left: auto; margin-right: auto;">
</p>

### 📥 Dataset Access

Please send a signed [Dataset Release Agreement](./AT-USTC%20Dataset%20Release%20Agreement.pdf) copy to **lxlkw@mail.ustc.edu.cn**. If your application is approved, we will send the download link for the dataset.

<details>
<summary>📋 Applicants</summary>

| 学校／单位 | 申请人 |
| --- | --- |
| 中国科学技术大学 | 王\*\* |
| 深圳大学 | 余\*\* |
| 河南大学 | 陈\*\* |
| 印度理工学院（印度） | Sagnik\*\* |
| 江西财经大学 | 毛\*\* |
| 南开大学 | 胡\*\* |
| 江苏理工学院 | 虞\*\* |
| 国油科技大学（马来西亚） | Haque\*\* |
| 浙江工商大学 | 司\*\* |
| 华中科技大学 | 邓\*\* |
| 杭州电子科技大学 | 彭\*\* |
| 胡志明市国家大学信息技术大学（越南） | Cáp\*\* |
| 重庆邮电大学 | 袁\*\* |
| 胡志明市国家大学信息技术大学（越南） | Trần\*\* |
| 世宗大学（韩国） | Joshua\*\* |
| 安徽大学 | Wei\*\* |
| 西安工业大学 | 刘\*\* |
| 重庆交通大学 | 陈\*\* |
| 华南理工大学 | 冼\*\* |
| VinUni大学（越南） | Tran\*\* |
| 个人 | 田\*\* |
| 中东技术大学（土耳其） | Artan\*\* |
| 武汉大学 | 包\*\* |
| 西藏民族大学 | 赵\*\* |
| 杭州电子科技大学 | 余\*\* |
| 济南大学 | 王\*\* |
| 南昌大学 | 张\*\* |
| 吉林大学 | 梁\*\* |
| 清华大学 | 李\*\* |
| 中国科学技术大学 | Wajahat\*\* |
| 大连海事大学 | 唐\*\* |
| 同济大学 | 杨\*\* |
| 重庆交通大学 | 官\*\* |
| 济南大学 | 王\*\* |
| 江西农业大学 | 汪\*\* |
| 浙江师范大学 | 吴\*\* |
| 西北工业大学 | 周\*\* |
| 电子科技大学 | 尹\*\* |
| 北京多维视通技术有限公司 | 朴\*\* |
| 安徽大学 | 章\*\* |
| 北京工业大学 | 杨\*\* |
| 福州大学 | 杨\*\* |
| 浙江大学 | 罗\*\* |
| 南京邮电大学 | 周\*\* |
| 武汉大学 | 段\*\* |

</details>

### 📊 Split Summary

| Split | IDs | Images | Notes |
| --- | ---: | ---: | --- |
| Training | 135 | 286,087 | Official training split |
| Validation | 135 | 55,060 | 20% held out from the training split |
| Testing | 135 | 117,512 | Another 135 IDs for evaluation |

The training and testing sets are split by identity in a 1:1 manner, and separate query/gallery sets are constructed for all six AT-ReID scenarios.

### 🗃️ Folder Structure

```text
AT-USTC/
├── p001-d01-c01/
│   ├── cam01-f0-0050.jpg
│   ├── cam01-f0-0100.jpg
│   └── ...
├── p001-d02-c02/
│   └── ...
└── ...
```

### 🏷️ File Naming

Example: `AT-USTC/p001-d01-c01/cam01-f0-0050.jpg`

| Token | Meaning | Range / Notes |
| --- | --- | --- |
| `p001` | person ID | `1-270` |
| `d01` | capture date ID | `1-13` |
| `c01` | clothing ID | clothing ID for the corresponding person |
| `cam01` | camera ID | `1-8` are RGB cameras, `9-16` are infrared cameras |
| `0050` | frame ID | frame ID of the video segment |
| `f0` | split flag | `0` training, `1` validation, `2-10` testing protocol |

### 🎛️ Scenario Flags

|  | DT-ST | DT-LT | NT-ST | NT-LT | AD-ST | AD-LT |
| --- | --- | --- | --- | --- | --- | --- |
| Query | `2` | `3` | `4` | `5` | `2,4` | `3,5` |
| Gallery | `6` | `7` | `8` | `9` | `6,8` | `7,9` |

### 🧪 Evaluation Protocol

- Training and testing identities are split in a `1:1` manner.
- Separate query/gallery sets are constructed for all six AT-ReID scenarios.
- Pure multi-shot evaluation may produce overly high rank-1 values, while pure single-shot evaluation weakens the meaning of mAP.
- Therefore, for each identity video clip with the same ID, camera, and clothing, we select **3 query images** and **3 gallery images**.
- Under this protocol, the gallery contains about **25 images per identity**, which is close to the multi-shot conditions of datasets such as Market1501, MSMT17, and PRCC.

## 🧠 Method Navigation

The root README only provides the task overview, dataset overview, and entry links.

- [`AT-ReID/`](./AT-ReID): 🧪 original version.
- [`AT-ReID-fast/`](./AT-ReID-fast): ⚡ GPT-5.4-refactored accelerated version.

## 📚 Citation

If this project helps your research, please cite:

```bibtex
@inproceedings{li2025ATreid,
  title     = {Towards Anytime Retrieval: A Benchmark for Anytime Person Re-Identification},
  author    = {Li, Xulin and Lu, Yan and Liu, Bin and Li, Jiaze and Yang, Qinhong and Gong, Tao and Chu, Qi and Ye, Mang and Yu, Nenghai},
  booktitle = {Proceedings of the Thirty-Fourth International Joint Conference on Artificial Intelligence, {IJCAI-25}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  pages     = {1467--1475},
  year      = {2025},
}
```

## 📮 Contact

If you have any questions, please feel free to contact us: **lxlkw@mail.ustc.edu.cn**
