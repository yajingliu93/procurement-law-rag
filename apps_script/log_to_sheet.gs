/**
 * 把採購法 RAG 的問答紀錄寫進 Google 試算表
 *
 * 用法：
 * 1. 新建一個 Google 試算表 → 擴充功能 → Apps Script
 * 2. 把這整段貼上，取代原本的內容
 * 3. 把下面 TOKEN 換成你自己想的一串字（跟 Streamlit Secrets 的 LOG_WEBHOOK_TOKEN 一樣）
 * 4. 部署 → 新增部署作業 → 類型選「網頁應用程式」
 *    執行身分：我；誰可以存取：任何人
 * 5. 把產生的網址貼到 Streamlit Secrets 的 LOG_WEBHOOK_URL
 *
 * 網址本身不會公開（只放在 Secrets），而且沒有正確 TOKEN 的請求會被拒絕。
 */

const TOKEN = '換成你自己想的一串字';
const SHEET_NAME = 'logs';

const COLUMNS = [
  'log_id', 'timestamp', 'source', 'session_id', 'question', 'answer',
  'retrieved_ids', 'retrieved_scores', 'top1_score', 'cited_ids', 'cited_not_in_context',
  'top_k', 'index_variant', 'embed_model', 'llm_model', 'reasoning_effort',
  'prompt_version', 'corpus_version', 'corpus_sha', 'app_version',
  'sec_retrieval', 'sec_llm', 'sec_total', 'tokens_in', 'tokens_out', 'error'
];

function doPost(e) {
  let data;
  try {
    data = JSON.parse(e.postData.contents);
  } catch (err) {
    return ContentService.createTextOutput('bad request');
  }
  if (data.token !== TOKEN) {
    return ContentService.createTextOutput('forbidden');
  }
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const sheet = ss.getSheetByName(SHEET_NAME) || ss.insertSheet(SHEET_NAME);
  if (sheet.getLastRow() === 0) {
    sheet.appendRow(COLUMNS);
  }
  const record = data.record || {};
  sheet.appendRow(COLUMNS.map(function (c) {
    return record[c] === undefined || record[c] === null ? '' : record[c];
  }));
  return ContentService.createTextOutput('ok');
}
