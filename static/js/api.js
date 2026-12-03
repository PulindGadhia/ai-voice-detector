/* Same-origin API client. Upload binaries directly and poll background jobs. */
const API = {
  async request(path, options = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), options.body ? 120000 : 20000);
    const headers = { ...options.headers };
    if (options.method && options.method !== 'GET') {
      headers['X-CSRF-Token'] = document.querySelector('meta[name="csrf-token"]')?.content || '';
    }
    try {
      const res = await fetch(path, { ...options, headers, signal: controller.signal, credentials: 'same-origin' });
      const body = await res.text();
      let payload;
      try { payload = JSON.parse(body); }
      catch { throw new Error(`The server returned HTTP ${res.status} instead of a result. It may be restarting or out of memory. Please retry.`); }
      if (!res.ok || !payload.success) {
        const error = new Error(payload.error || `Request failed (HTTP ${res.status}).`);
        error.status = res.status;
        throw error;
      }
      return payload;
    } catch (err) {
      if (err.name === 'AbortError') throw new Error('The server took too long to respond. Reload to resume an accepted analysis, or retry the upload.');
      if (err instanceof TypeError) throw new Error('Could not reach the server. Check your connection and try again.');
      throw err;
    } finally { clearTimeout(timeout); }
  },

  async predict(audio, filename, onProgress) {
    const body = new FormData();
    body.append('audio', audio, filename);
    const response = await this.request('/api/predict', { method: 'POST', body });
    sessionStorage.setItem('avd-pending-job', response.data.job_id);
    return this.waitForJob(response.data.job_id, onProgress);
  },

  async waitForJob(jobId, onProgress) {
    const deadline = Date.now() + 15 * 60 * 1000;
    let failures = 0;
    while (Date.now() < deadline) {
      let response;
      try {
        response = await this.request(`/api/jobs/${encodeURIComponent(jobId)}`);
        failures = 0;
      } catch (err) {
        if ([403, 404].includes(err.status)) sessionStorage.removeItem('avd-pending-job');
        if ([403, 404].includes(err.status) || ++failures >= 3) throw err;
        await new Promise(resolve => setTimeout(resolve, 2000));
        continue;
      }
      const job = response.data;
      onProgress?.(job);
      if (job.status === 'complete' || job.status === 'failed') {
        sessionStorage.removeItem('avd-pending-job');
        if (job.status === 'failed') throw new Error(job.error || 'Analysis failed. Please retry.');
        return { success: true, data: job.result };
      }
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
    throw new Error('Analysis is still pending. Reload this page to resume checking its progress.');
  },

  history(limit = 100, offset = 0) {
    return this.request(`/api/history?limit=${limit}&offset=${offset}`);
  },
  async allHistory() {
    let offset = 0;
    const records = [];
    while (true) {
      const page = await this.history(200, offset);
      records.push(...page.data);
      if (!page.has_more) return { success: true, data: records };
      offset = page.next_offset;
    }
  },
  deleteRecord(id) { return this.request(`/api/history/${encodeURIComponent(id)}`, { method: 'DELETE' }); },
  clearHistory() { return this.request('/api/history/clear', { method: 'DELETE' }); },
  stats() { return this.request('/api/stats'); },
  health() { return this.request('/api/health'); },
  metrics() { return this.request('/api/metrics'); },
};
