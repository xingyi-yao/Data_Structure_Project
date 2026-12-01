# 三阶段同提示原始续写（开发材料）

使用固定开发提示的第一条，事先固定顺序，不按效果选题。基础阶段5000步后扩充语料并重启学习率；这不是全程相同数据/调度的单因素实验。开发开头可能与训练开头重合，不能充当独立故事测试。

每阶段temperature=0.8、top-k=20、seed=42、新token预算160、无KV缓存。最终验收另采用冻结的0.7/192-token协议，不能把二者视为同协议评分。

## 早期：累计500步

提示：Once upon a time there was a little girl named Emma.

```text
 Every day she would go to eat. She was a big bang it and saw a big little bird. She saw a beautiful big box and wanted to be nice and she didn't eat. She asked her mom said, but it was so much. She took a big noise. She told her mom her mum and tried to the big eyes. She looked at it with her mommy for her and she said her mommy
```

完整原始文件：`docs/experiments/training_extension/stories_bpe2048_5000/samples_early.json`。

## 中期：累计10,000步

提示：Once upon a time there was a little girl named Emma.

```text
 Every day she would go to the market with her mum. One day, the market was setting to a very special market. Emma had never seen an exit before, so she ran to the market.
On the market, she saw a big bag of marriage that she really wanted. "Can I see what it is?" she asked.
Her Mummy said, "That's a great marriage to buy that
```

完整原始文件：`docs/experiments/training_extension/stories_bpe_expanded_10000/samples_middle.json`。

## 末期：累计15,000步

提示：Once upon a time there was a little girl named Emma.

```text
 Every morning she would go to the market with her mum. One day, the market was full of yummy treats! Emma asked her mum what she was doing, but her mum said it was time to come to the market.
At first Emma was so excited. She was so excited! She ran out of the market and took a closer look. She saw a big, juicy apple tree. Emma was so happy
```

完整原始文件：`docs/experiments/training_extension/stories_bpe_expanded_10000/samples_end.json`。
