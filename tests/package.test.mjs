import assert from 'node:assert/strict';
import { test } from 'node:test';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { checkPackage } from '../scripts/check-package.mjs';

const target = process.env.WASM_TARGET ?? 'wasm32-unknown-unknown';
const directory = resolve(process.env.PKG_DIR ?? (target === 'wasm64-unknown-unknown' ? 'pkg-wasm64' : 'pkg'));

test('package metadata and compiled memory match the selected target', () => {
  checkPackage(directory, target);
});

const api = await import(pathToFileURL(resolve(directory, 'wasm_similarity.js')).href);

test('scalar and batch APIs accept the same typed arrays and numeric sizes', () => {
  const a = new Float64Array([1, 0]);
  const b = new Float64Array([0, 1]);
  assert.equal(api.cosine_similarity(a, a), 1);
  assert.equal(api.cosine_distance(a, b), 1);
  assert.equal(api.squared_euclidean_distance(a, b), 2);
  assert.deepEqual(
    api.cosine_similarity_dataspace(new Float64Array([0, 1, 1, 0]), 2, 2, a),
    new Float64Array([1, 1]),
  );
  assert.equal(api.jaccard_index(new Int32Array([1, 2]), new Int32Array([2, 3])), 1 / 3);
});

test('raw pointers remain numeric byte offsets usable by typed arrays', () => {
  const pointer = api.alloc_f64(2);
  try {
    assert.equal(typeof pointer, 'number');
    assert.ok(Number.isSafeInteger(pointer) && pointer > 0);
    new Float64Array(api.wasm_memory().buffer, pointer, 2).set([3, 4]);
    assert.equal(api.euclidean_distance_raw(pointer, 2, pointer, 2), 0);
  } finally {
    api.dealloc_f64(pointer, 2);
  }
});

test('SimilarityContext supports all metrics, buffer reuse, and freeing', () => {
  const context = new api.SimilarityContext(2);
  try {
    context.setA(new Float64Array([1, 0]));
    context.setB(new Float64Array([0, 1]));
    assert.equal(context.cosineSimilarity(), 0);
    assert.equal(context.cosineDistance(), 1);
    assert.equal(context.euclideanDistance(), Math.sqrt(2));
    assert.equal(context.squaredEuclideanDistance(), 2);
    context.setB(new Float64Array([1, 0]));
    assert.equal(context.cosineSimilarity(), 1);
  } finally {
    context.free();
    context.free();
  }
});

test('TopK matches full ranking for each metric across batches', () => {
  const query = new Float64Array([1, 0]);
  const candidates = new Float64Array([0, 3, NaN, 0, -1, 0, 2, 1, 1, 0, 1, 2, 3, 4, 0, 0]);
  const k = 3;
  const metrics = [
    [api.TopKMetric.CosineDistance, api.cosine_distance_dataspace],
    [api.TopKMetric.CosineSimilarity, api.cosine_similarity_dataspace],
    [api.TopKMetric.EuclideanDistance, api.euclidean_distance_dataspace],
    [api.TopKMetric.SquaredEuclideanDistance, api.squared_euclidean_distance_dataspace],
  ];

  for (const [metric, fullRanking] of metrics) {
    const search = new api.TopK(query, k, metric);
    try {
      assert.deepEqual(search.results(), new Float64Array());
      search.addBatch(candidates.subarray(0, 4));
      search.addBatch(new Float64Array());
      search.addBatch(candidates.subarray(4, 10));
      search.addBatch(candidates.subarray(10));
      const expected = fullRanking(candidates, candidates.length / 2, 2, query).slice(0, k * 2);
      assert.deepEqual(search.results(), expected);
    } finally {
      search.free();
    }
  }
});

test('TopK retains the earliest ties and can continue after a rejected batch', () => {
  const query = new Float64Array([1, 0]);
  const search = new api.TopK(query, 2);
  try {
    query[0] = -1;
    search.addBatch(new Float64Array([0, 1, 1, 0]));
    const snapshot = search.results();
    assert.throws(() => search.addBatch(new Float64Array([1, 0, -1])), /multiple of the query dimension/);
    search.addBatch(new Float64Array([1, 0, 1, 0]));
    assert.deepEqual(search.results(), new Float64Array([0, 1, 0, 2]));
    assert.deepEqual(snapshot, new Float64Array([0, 1, 1, 0]));
  } finally {
    search.free();
  }
});

test('TopK validates its query dimension and result limit', () => {
  const query = new Float64Array([1]);
  assert.throws(() => new api.TopK(new Float64Array(), 1), /at least one dimension/);
  for (const k of [-1, 0.5, NaN, Infinity, 2 ** 32]) {
    assert.throws(() => new api.TopK(query, k), /k must be an integer/);
  }

  const empty = new api.TopK(query, 0);
  const large = new api.TopK(query, 2 ** 32 - 1);
  try {
    const candidates = new Float64Array([0, -1, 1]);
    empty.addBatch(candidates);
    large.addBatch(candidates);
    assert.deepEqual(empty.results(), new Float64Array());
    assert.deepEqual(large.results(), new Float64Array([0, 2, 2, 1]));
  } finally {
    empty.free();
    large.free();
  }
});
