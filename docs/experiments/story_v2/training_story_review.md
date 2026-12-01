# 固定100篇训练故事全文审阅

按长度四档各25篇审阅，由执行助手完成，尚非成员C独立复核。童话、拟人和悲剧不自动剔除；关注人物/物品状态、事件衔接、重复与结尾。分层抽样不是总体均匀抽样，不把13/100外推为全语料错误率。

13篇标记为不适合本轮强化，其中4篇实际在选中课程数据内，派生训练数据剩23996篇。其他记录未获得全量语义认证，旧数据文件不覆盖。

| 序号 | ID | token | 决策 | 观察 |
|---:|---|---:|---|---|
| 1 | story-d8ec2e38fc9006589f28 | 241 | retain_with_observation | 发现头骨后告诉母亲，人物和处理链清楚。 |
| 2 | story-ad13b13d5ebd6a91aa36 | 248 | retain_with_observation | 蛇找朋友到女孩接纳，主线清楚；unite时态生硬。 |
| 3 | story-d6fee1deb833f239aaf6 | 256 | exclude_from_v2_training | 饥饿、厕所笑话与突然出现食物缺少关系。 |
| 4 | story-401f78f4490527ca137b | 255 | retain_with_observation | 女孩怕冰屋，父亲讲解后消除恐惧，关系清楚。 |
| 5 | story-44dbf4323ce0450efe46 | 217 | retain_with_observation | 番茄烘干过头，结果与动作对应，结尾消极但非逻辑错误。 |
| 6 | story-49b159916b857eee654d | 256 | retain_with_observation | 失家小鸟进入家庭，找到归宿，主线清楚。 |
| 7 | story-16321b16d0bfa5f1f60a | 172 | retain_with_observation | 小鸟拜访邻居并玩耍，短篇完整。 |
| 8 | story-3fdd9f9262e3b72ec6d9 | 255 | retain_with_observation | 摘玫瑰被刺后母亲帮助，动作衔接清楚。 |
| 9 | story-0aaa6401e8020b8667de | 242 | exclude_from_v2_training | watch trumpet反复代替演奏，搭配错误且重复推进不足。 |
| 10 | story-9d24a82a8bbb3d0cf379 | 236 | retain_with_observation | 女孩制作领带送父亲，事件一致；纸墨与领带材料交代较粗。 |
| 11 | story-1be4bdb35dffed5cbd72 | 242 | retain_with_observation | 灰色田野人员消失，黑暗结尾成立但消失机制无铺垫。 |
| 12 | story-3caf05c37b6f894c005a | 244 | retain_with_observation | 海边潮水后转冰淇淋，时间顺序明确，称重问题略突兀。 |
| 13 | story-7ec848a2c01ee1e5ef7f | 255 | exclude_from_v2_training | 牛肉先说融化，后说烤硬发苦，同一过程解释矛盾。 |
| 14 | story-6ebb0ef42a0279c9ccb5 | 181 | retain_with_observation | 女孩被浪冲倒逃离海边，事件连贯。 |
| 15 | story-4fa477b49875b969958c | 249 | retain_with_observation | 男孩观察松鼠并惊喜，important修饰刻意但人物一致。 |
| 16 | story-654ae3cce982b061dd18 | 247 | retain_with_observation | 士兵两次求助态度转变无解释，主线存在但因果薄弱。 |
| 17 | story-471292e309c6136f9239 | 255 | retain_with_observation | 准备考试取得许可证，目标与结果一致，细节笼统。 |
| 18 | story-69448bb2305795676356 | 219 | retain_with_observation | 鸭子把笔当玩具，动物童话设定不直接判错。 |
| 19 | story-eda64dd883e59a5cbaed | 232 | retain_with_observation | 母女看日落，路上小插曲与结尾一致。 |
| 20 | story-834a2aa030b23ecc2277 | 231 | retain_with_observation | 男孩在树下收集叶子石子带回家，关系清楚。 |
| 21 | story-278fc8feb4995ad4ae69 | 252 | retain_with_observation | 发现棒棒糖后与母亲分享，故事链清楚。 |
| 22 | story-31c1cae4947020d3b5b0 | 236 | retain_with_observation | 螃蟹找到毯子带回家，按动物童话理解，非现实性不自动剔除。 |
| 23 | story-81af72a45553c9a41d71 | 226 | exclude_from_v2_training | 呼啦圈起初拿在手里，后突然说太深陷入地面，状态缺乏转换。 |
| 24 | story-a7a260a75442a423f487 | 238 | exclude_from_v2_training | 吃点心使人干净的因果与主要动作无合理关联。 |
| 25 | story-d684c9b3525e1e816f3b | 231 | retain_with_observation | Bob早餐、看鸟、回家晚餐，时间人物保持一致。 |
| 26 | story-b84483ed6daf60cafa10 | 261 | retain_with_observation | 鸭子尝试湖水后其他动物加入，叙事连贯；一次试验不构成现实安全证明。 |
| 27 | story-afbbb21b1cabaae88c11 | 327 | retain_with_observation | 火箭室内飞被父母劝阻后转室外，主线明确。 |
| 28 | story-0326e1fd7bc02d6e9682 | 306 | retain_with_observation | 一家餐馆点餐与离开，事件完整。 |
| 29 | story-06868d84e563476962cf | 317 | retain_with_observation | 办公室袭击由保安制止，情节冲突强但人物因果可跟随。 |
| 30 | story-3fd067fd6f02eb2c6a42 | 291 | retain_with_observation | 红衣需洗，换蓝衣等洗好，物品状态一致。 |
| 31 | story-4d8b9603de72e59d7cfc | 372 | retain_with_observation | 女孩给鹅取名，互动与结尾一致。 |
| 32 | story-7612f308e6b9888aa274 | 364 | retain_with_observation | 兔子找蛋、打不开、朋友帮助，主线清楚；从此不虚弱结论略夸张。 |
| 33 | story-2f0a21132ace06e8395b | 263 | retain_with_observation | 母女买冰淇淋坐下享用，短篇完整。 |
| 34 | story-2a87a450fd2a5926f8a0 | 306 | retain_with_observation | 男孩疲累仍采花带回家，动机与结果一致。 |
| 35 | story-7b5f5ccc9bacf9a52e3a | 311 | retain_with_observation | 公主探索岛屿后返船，场景和人物一致。 |
| 36 | story-cc7aec417c5fa89693ff | 319 | retain_with_observation | 父子按地图找到宝箱，线索与结果一致。 |
| 37 | story-542cf8e7af5e10e7e443 | 366 | retain_with_observation | 母女睡前唱歌遇雷雨去睡觉，主线可跟随，sign用法需语境。 |
| 38 | story-f7cd868f77bdd3dab435 | 348 | retain_with_observation | 玩具交流、感到冷后进屋取暖，事件自然。 |
| 39 | story-14b326cf7544e27645e3 | 375 | retain_with_observation | 北极旅行与告别，设定夸张但童话叙事完整。 |
| 40 | story-c611aced75759351d49b | 286 | exclude_from_v2_training | 异响引发害怕，母亲查看后突然带冰淇淋，异响未解释且结果脱节。 |
| 41 | story-64bf4bf2e1c49107bc83 | 340 | retain_with_observation | 母女一起准备梨汁馅饼，人物与动作一致。 |
| 42 | story-51adddb69e88453dd228 | 344 | retain_with_observation | 橡实变树有时间压缩，set on branch搭配不当，仍有明确事件链。 |
| 43 | story-f7bd9d0204dcd3167fde | 334 | retain_with_observation | 共同捉蟋蟀再放生，问题、协作与结果明确。 |
| 44 | story-75fdc6483758e7096851 | 323 | retain_with_observation | 许愿洞穴冒险回家，魔法设定允许超现实变化。 |
| 45 | story-7a7be3bcf5cf64e8879f | 310 | retain_with_observation | 国王与女孩共舞后告别，人物事件一致。 |
| 46 | story-e83eecd24f12c20f973b | 352 | retain_with_observation | 机器人掉落后变成卡树，过渡不足，但寻找救助主线存在。 |
| 47 | story-ef7a251c7620c13be5b0 | 308 | retain_with_observation | 面条出现不明物，移除后继续吃，身份未解但主线尚可辨。 |
| 48 | story-0885a5b3576d87626a00 | 326 | retain_with_observation | 女孩和母亲用弹珠探索花园，前后动作相连。 |
| 49 | story-4c984f042f7b6bea110c | 332 | retain_with_observation | 孩子独自Safari生病死亡，悲剧结尾不是自动判错理由。 |
| 50 | story-3d1e65084adbbe911cb1 | 303 | retain_with_observation | 公园遇雨再见彩虹，天气变化与人物反应连贯。 |
| 51 | story-fe450f704bde36487137 | 499 | retain_with_observation | 堵车不能去动物园，结尾仍等待且反复希望；无解不等于断句，重复需注意。 |
| 52 | story-f0b04187c16736cbe5e4 | 496 | retain_with_observation | 尺蠖遇新朋友，结尾from one simple inch搭配勉强。 |
| 53 | story-d1af79ab9532882dc04c | 398 | retain_with_observation | 甲虫藏叶恶作剧，前后动作与结尾一致。 |
| 54 | story-f50734ca65f281307203 | 411 | exclude_from_v2_training | 煤炭反光让花获得力量，未交代魔法，物理与因果关系牵强。 |
| 55 | story-d0688548bdcdff868468 | 429 | exclude_from_v2_training | 精灵已到机场却再次要求去机场，想坐飞机的目标未兑现。 |
| 56 | story-0c0cdc81f040528cd5f0 | 390 | retain_with_observation | 女孩在围栏边与鸟游戏，童话设定下可理解。 |
| 57 | story-3300aead7ff50bc5d479 | 390 | exclude_from_v2_training | 会叫的华夫饼、树与猫头鹰突然串联，核心物品功能和事件衔接弱。 |
| 58 | story-3122384f9a633864d3a5 | 417 | retain_with_observation | 手机收拾、狗惊吓、朋友道歉三段日常事件，段间关系弱但时间顺序明确。 |
| 59 | story-dc7011775e7af637d766 | 388 | retain_with_observation | 纸巾与球卡树是同一天两件事，人物与地点保持。 |
| 60 | story-b27bb04441de57aa3ad1 | 480 | retain_with_observation | 争干草引来猫并和解，重复对话为两人争执而非模型循环。 |
| 61 | story-abde28423146374db51d | 392 | exclude_from_v2_training | 起初母亲穿漂亮衬衫，结尾女孩展示她的衬衫，物品所属变化缺乏交代。 |
| 62 | story-7016d65b17cb92b16e77 | 386 | retain_with_observation | 柜内腐烂物引出保管物品的道理，解释与动作一致。 |
| 63 | story-1583242542f444c0b782 | 404 | retain_with_observation | 玩具熊补丁交给母亲处理后移除，状态和人物一致。 |
| 64 | story-bc4f3c975173f214a543 | 393 | retain_with_observation | 兄妹玩火柴的叙事前后相连，教育导向有问题，但不以道德偏好冒充逻辑错误。 |
| 65 | story-0f86ac8f0cb42f831dba | 424 | retain_with_observation | serious shop修饰刻意，购物主线与选择物品一致。 |
| 66 | story-e53e1e38899ce90eb429 | 470 | retain_with_observation | 积木桥装饰后展示，plain与形状表述略矛盾，核心事件清楚。 |
| 67 | story-62f3f535496656fef8e9 | 408 | retain_with_observation | 女孩听会说话的树建议拿酸橙回家，明确童话设定，动作相连。 |
| 68 | story-ac60fc02b2edcd2f98be | 385 | retain_with_observation | 扭蛋机投币不足，求助银行职员后成功，问题与处理对应。 |
| 69 | story-34d02684a644533626f5 | 418 | retain_with_observation | 鸭子带尖石学飞，石头用途不清，鼓励后飞行的主线可辨。 |
| 70 | story-b668a6224827c9557170 | 411 | retain_with_observation | 画家安慰摔伤女孩，绘画使其情绪好转，不等于医治伤口。 |
| 71 | story-0e72290af23adc15ef0b | 428 | retain_with_observation | 暴雨后重见沙地，结尾每逢下雨玩沙与先前躲雨对照生硬。 |
| 72 | story-88221d60ed2d28b5bc2f | 445 | retain_with_observation | 士兵发现营火后加入同伴，地点与人物一致。 |
| 73 | story-6123a10cb059a3ff4903 | 388 | retain_with_observation | 母女探索富裕国度，描写笼统但主线稳定。 |
| 74 | story-19502428d7b3cea98803 | 419 | retain_with_observation | 孩子按烤箱按钮导致蛋糕烤焦，道歉再做新蛋糕，因果和结果明确。 |
| 75 | story-12ff2ad3a1877659fb69 | 396 | retain_with_observation | 女孩受伤由家人送医后恢复，人物与处理链清楚。 |
| 76 | story-b2717a0a664a64142c75 | 558 | retain_with_observation | 朋友互嘲狗后与狗和解，称谓变化属于争执内容而非叙述人物混乱。 |
| 77 | story-17bb8f45df85a4c59f76 | 580 | retain_with_observation | 母亲忙完给灯换灯泡，等待与结果完整。 |
| 78 | story-f9abdcfed004822b7f01 | 814 | retain_with_observation | 探索树洞惊动松鼠，解释后获邀请看收藏，冲突化解清楚。 |
| 79 | story-f7b83f7b1143ec2b69d1 | 1063 | retain_with_observation | 贪心切大蛋糕掉地，母亲教导后分享剩余蛋糕，事件链可跟随。 |
| 80 | story-d3f751eed5f7d6bab6fd | 868 | retain_with_observation | 玩骑士惊醒狗后道歉，结尾外貌寓意与具体事件匹配较弱。 |
| 81 | story-9626e47bae32ea3b3453 | 821 | retain_with_observation | 女孩误玩针刺手，母亲清理并改用珠子，人物与结果明确。 |
| 82 | story-6decc6c8f5f30f2119c1 | 807 | retain_with_observation | 玩具熊失踪后写信归来，童话人格化设定可接受；seat反复误用为sit。 |
| 83 | story-bd38c0549f04a400ba14 | 669 | retain_with_observation | 系鞋带被气球吸引，最后记起鞋带再出发，伏笔有回收。 |
| 84 | story-502c5d55319c79683354 | 690 | retain_with_observation | 双胞胎讨论换牙与牙仙后睡觉，主线一致；三岁掉牙属于年龄设定疑点。 |
| 85 | story-0597962deea20824ae11 | 659 | retain_with_observation | 发现骨架求助，母亲给恐龙可能性，保留疑问不自动判错。 |
| 86 | story-1743a78b47208b52681a | 768 | exclude_from_v2_training | 真熊追逐与纸箱海盗游戏混合，结尾无视仍咆哮的熊却快乐玩耍，危险/事件状态未解决。 |
| 87 | story-3a553143e60034342837 | 547 | retain_with_observation | 孩子与父母接触海豚后告别，人物事件一致。 |
| 88 | story-5b41fd6d3a11112829d0 | 671 | retain_with_observation | 拥抱松树转为与朋友亲吻后吃点心，主线松散但明确时间顺序。 |
| 89 | story-ed8ac6a0ecbb7c1c2fe3 | 967 | retain_with_observation | 孩子尝试辣椒，回忆过去尝沙拉后接受，前后动机明确。 |
| 90 | story-14e261fd79665bf82864 | 800 | retain_with_observation | 争抢灯后道歉分享，冲突与处理清楚。 |
| 91 | story-0d23bbe4a8c258fab950 | 516 | exclude_from_v2_training | 鸟离开被解释成让食物给陌生男子，未提供支持该意图的情节。 |
| 92 | story-cf9b69e93468e8bdbfe2 | 712 | exclude_from_v2_training | 与青蛙和解后突然说忘记黑暗，前文没有黑暗情境。 |
| 93 | story-87a0f0436a8eec304aaf | 620 | retain_with_observation | 一顶小冠同时卡在两个头上，夸张动作，其他争抢与轮流的主线清楚。 |
| 94 | story-3b212f403c468638f9e5 | 746 | retain_with_observation | 怕吵小羊到理解孤独并一起玩，人物和动机一致。 |
| 95 | story-751a79f3260d2c50df2c | 966 | retain_with_observation | 爬树被狗吓落受伤，由母亲照料并反思，事件与后果相连。 |
| 96 | story-f7eecd66e77d6247f8a9 | 761 | retain_with_observation | 纸箱被狗破坏、追赶后母亲救助并换玩具，事件清楚。 |
| 97 | story-568b5348bfd3eebd37f4 | 529 | retain_with_observation | 纸箱公主游戏遭火灾的悲剧有明确收尾，悲剧不是语义错误。 |
| 98 | story-3ac2dadc1a406d9e4122 | 867 | retain_with_observation | 女孩吹口哨陪修车工，修好车后告别，动机与结果一致。 |
| 99 | story-c0cdd8f57e9e2f9190c2 | 555 | retain_with_observation | 女孩向父亲展示舞蹈并获鼓励，人物事件完整。 |
| 100 | story-b0200fa58ef5cb33b608 | 929 | retain_with_observation | 舞者体重与饮食对话有明确目标与变化，非现实医疗建议。 |
