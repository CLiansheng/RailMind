
<script setup>
// 接收后端返回的文档对象
defineProps({
  source: {
    type: Object,
    required: true
  },

  index: {
    type: Number,
    default: 0
  }
})

// 格式化真实检索分数
function formatScore(value) {
  if (value === null || value === undefined) {
    return '—'
  }

  const score = Number(value)

  return Number.isFinite(score)
    ? score.toFixed(4)
    : '—'
}
</script>

<template>
  <details class="source-card">

    <summary>

      <span class="source-number">
        {{ source.citation_id ?? index + 1 }}
      </span>

      <div class="source-heading">

        <strong>
          {{ source.source || '未知来源' }}
        </strong>

        <small>
          第 {{ source.page ?? '—' }} 页
        </small>

      </div>

      <span class="source-arrow">⌄</span>

    </summary>

    <!-- 原始参考文本 -->
    <div class="source-text">
      {{ source.text || '暂无原始文本' }}
    </div>

    <!-- 真实检索评分 -->
    <div class="source-scores">

      <div>
        <span>Dense</span>
        <strong>
          {{ formatScore(source.dense_score) }}
        </strong>
      </div>

      <div>
        <span>BM25</span>
        <strong>
          {{ formatScore(source.sparse_score) }}
        </strong>
      </div>

      <div>
        <span>RRF</span>
        <strong>
          {{ formatScore(source.rrf_score) }}
        </strong>
      </div>

      <div>
        <span>Reranker</span>
        <strong>
          {{ formatScore(source.rerank_score) }}
        </strong>
      </div>

    </div>

  </details>
</template>
