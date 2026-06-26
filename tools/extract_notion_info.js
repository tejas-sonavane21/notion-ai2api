/**
 * notion.ai2api -- manual account-info extractor (browser console fallback).
 *
 * PREFERRED: run `python tools/login.py`, which launches a temporary Chrome/Edge
 * debug window and reads token_v2 automatically over the DevTools Protocol.
 *
 * Use THIS script only if the automated login can't run. token_v2 is an httpOnly
 * cookie, so page JavaScript (document.cookie) CANNOT read it -- this script
 * extracts everything else automatically (space_id, user_id, space_view_id,
 * user_name, user_email) and then asks you to paste token_v2 once, so the JSON
 * it outputs is COMPLETE and can be fed straight into `python tools/build_key.py`.
 *
 * Steps:
 *   1. Log in at https://www.notion.so and switch to the account you want.
 *   2. F12 -> Application -> Cookies -> https://www.notion.so -> copy the VALUE
 *      of the row named "token_v2" (the value now begins with "v03:").
 *   3. F12 -> Console -> paste this whole script -> Enter.
 *   4. Pick the account/workspace if prompted, then paste token_v2 when asked.
 *   5. The resulting JSON is copied to your clipboard; paste it into build_key.py.
 */
(async () => {
  const TOKEN_PREFIXES = ['v02:', 'v03:'];
  const unwrap = (n) => (n && (n.value?.value || n.value || n)) || {};

  async function post(path) {
    const r = await fetch(path, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: '{}',
      credentials: 'include',
    });
    return r.json();
  }

  try {
    const users = {};       // user_id   -> { name, email }
    const spaces = {};      // space_id  -> { name, plan }
    const spaceViews = {};  // space_id  -> space_view_id

    function collect(map) {
      if (!map || typeof map !== 'object') return;
      for (const [uid, raw] of Object.entries(map.notion_user || {})) {
        if (users[uid]) continue;
        const v = unwrap(raw);
        users[uid] = {
          name: v.given_name || v.name || v.family_name || '',
          email: v.email || '',
        };
      }
      for (const [sid, raw] of Object.entries(map.space || {})) {
        if (spaces[sid]) continue;
        const v = unwrap(raw);
        spaces[sid] = { name: v.name || '', plan: v.plan_type || v.subscription_tier || '' };
      }
      for (const [svid, raw] of Object.entries(map.space_view || {})) {
        const v = unwrap(raw);
        if (v.space_id && !spaceViews[v.space_id]) spaceViews[v.space_id] = svid;
      }
    }

    // getSpaces returns one record map per user (richest multi-account source).
    try {
      const d1 = await post('/api/v3/getSpaces');
      if (d1 && typeof d1 === 'object' && !d1.recordMap) {
        for (const perUser of Object.values(d1)) collect(perUser);
      }
    } catch (e) { /* fall back to loadUserContent */ }

    // loadUserContent fills any gaps.
    try {
      const d2 = await post('/api/v3/loadUserContent');
      collect((d2 && d2.recordMap) || {});
    } catch (e) { /* ignore */ }

    const userList = Object.entries(users);
    if (userList.length === 0) {
      console.error('\u274c No users found. Make sure you are logged in to Notion.');
      return;
    }

    const cookieUserId = (document.cookie.split(';').map((c) => c.trim())
      .find((c) => c.startsWith('notion_user_id=')) || '').split('=')[1] || '';

    // ----- choose user -----
    let userId, userName, userEmail;
    if (userList.length === 1) {
      userId = userList[0][0];
      userName = userList[0][1].name;
      userEmail = userList[0][1].email;
    } else {
      const text = userList.map(([uid, u], i) =>
        `[${i}] ${u.name || '(unknown)'} ${u.email ? '(' + u.email + ')' : ''}` +
        `${uid === cookieUserId ? '  <- active' : ''}`).join('\n');
      const idx = prompt(`Select the account to extract:\n\n${text}\n\nEnter number (0-${userList.length - 1}):`);
      const chosen = userList[parseInt(idx, 10)];
      if (!chosen) { console.error(`\u274c invalid selection: ${idx}`); return; }
      userId = chosen[0];
      userName = chosen[1].name;
      userEmail = chosen[1].email;
    }

    // ----- choose workspace -----
    const spaceList = Object.entries(spaces).map(([id, s]) => ({
      space_id: id, name: s.name, plan: s.plan, space_view_id: spaceViews[id] || '',
    }));
    if (spaceList.length === 0) { console.error('\u274c No workspaces found.'); return; }
    let space;
    if (spaceList.length === 1) {
      space = spaceList[0];
    } else {
      const text = spaceList.map((s, i) =>
        `[${i}] ${s.name || '(' + s.space_id.slice(0, 13) + '...)'}` +
        `${s.plan ? '  plan: ' + s.plan : ''}`).join('\n');
      const idx = prompt(`Select the workspace (the one with AI features):\n\n${text}\n\nEnter number (0-${spaceList.length - 1}):`);
      space = spaceList[parseInt(idx, 10)];
      if (!space) { console.error(`\u274c invalid selection: ${idx}`); return; }
    }

    // ----- token_v2 (httpOnly: must be pasted, JS cannot read it) -----
    let tokenV2 = (prompt(
      'Paste the token_v2 cookie VALUE\n' +
      '(DevTools -> Application -> Cookies -> row "token_v2"; it begins with v03:):'
    ) || '').trim();
    if (!tokenV2) {
      tokenV2 = 'YOUR_TOKEN_V2';
      console.warn('\u26a0\ufe0f No token pasted -- token_v2 set to placeholder; replace it before use.');
    } else if (!TOKEN_PREFIXES.some((p) => tokenV2.startsWith(p))) {
      console.warn(`\u26a0\ufe0f token_v2 does not start with ${TOKEN_PREFIXES.join('/')} -- double-check you copied the right cookie value.`);
    }

    // ----- output (shape matches login.py --json and build_key.py input) -----
    const account = {
      token_v2: tokenV2,
      space_id: space.space_id,
      user_id: userId,
      space_view_id: space.space_view_id,
      user_name: userName,
      user_email: userEmail,
    };
    const json = JSON.stringify(account, null, 2);

    console.log('%c\u2705 Extraction complete', 'color:#00c853;font-weight:bold;font-size:14px');
    console.log(`   user: ${userName || '(unknown)'}   workspace: ${space.name || space.space_id.slice(0, 13) + '...'}`);
    console.log(json);
    console.log('%c\u27a1 Paste this JSON into:  python tools/build_key.py', 'color:#2196f3');

    try {
      await navigator.clipboard.writeText(json);
      console.log('%c\ud83d\udccb Copied to clipboard.', 'color:#00c853');
    } catch (e) {
      console.log('%c\ud83d\udccb Could not auto-copy -- select the JSON above and copy manually.', 'color:#ff9800');
    }
  } catch (e) {
    console.error('\u274c extraction failed:', e && e.message ? e.message : e);
  }
})();
