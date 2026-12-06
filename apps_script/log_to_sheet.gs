/**
 * 把採購法 RAG 的問答紀錄寫進 Google 試算表
 * - 問答寫進 logs 分頁
 * - 回饋（event 開頭是 feedback 的紀錄）寫進 feedback 分頁，第一筆回饋進來時自動建立
 *
 * 第一次設定：
 * 1. 新建一個 Google 試算表 → 擴充功能 → Apps Script
 * 2. 把這整段貼上，取代原本的內容
 * 3. 把下面 TOKEN 換成你自己想的一串字（跟 Streamlit Secrets 的 LOG_WEBHOOK_TOKEN 一樣）
 * 4. 部署 → 新增部署作業 → 類型選「網頁應用程式」
 *    執行身分：我；誰可以存取：所有人
 * 5. 把產生的網址貼到 Streamlit Secrets 的 LOG_WEBHOOK_URL
 *
 * 之後改程式時，網址不要換：
 *    部署 → 管理部署作業 → 鉛筆圖示 → 版本選「新版本」→ 部署
 *    （用「新增部署作業」會產生新網址，就得回 Streamlit 改 Secrets）
 *
 * 欄位會自動補：app 送來的紀錄多了新欄位，就自動加在最右邊，不用再改這支程式。
 * 網址本身不會公開（只放在 Secrets），而且沒有正確 TOKEN 的請求會被拒絕。
 */

const TOKEN = '換成你自己想的一串字';
const SHEET_NAME = 'logs';
const FEEDBACK_SHEET_NAME = 'feedback';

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

  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    const ss = SpreadsheetApp.getActiveSpreadsheet();
    const record = data.record || {};
    const name = String(record.event || '').indexOf('feedback') === 0 ? FEEDBACK_SHEET_NAME : SHEET_NAME;
    const sheet = ss.getSheetByName(name) || ss.insertSheet(name);

    let headers = [];
    if (sheet.getLastRow() > 0) {
      headers = sheet.getRange(1, 1, 1, sheet.getLastColumn()).getValues()[0];
    }
    const missing = Object.keys(record).filter(function (k) { return headers.indexOf(k) === -1; });
    if (missing.length > 0) {
      headers = headers.concat(missing);
      sheet.getRange(1, 1, 1, headers.length).setValues([headers]);
    }

    sheet.appendRow(headers.map(function (h) {
      return record[h] === undefined || record[h] === null ? '' : record[h];
    }));
  } finally {
    lock.releaseLock();
  }
  return ContentService.createTextOutput('ok');
}
