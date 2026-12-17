"""Grid rules for replay (shadow) robot rows in the ACBL and FFBridge Elo apps: a robot row has a Player_ID that
starts with "S:"; it is tinted and italic, its rank is shown in parentheses (an as-if place, not a real rank), and
a rank sort puts it just above the real player of the same rank."""

# Replay robot rows: tinted and italic.
REPLAY_ROW_STYLE_JS = """
function(params) {
    if (params.data && typeof params.data.Player_ID === 'string' && params.data.Player_ID.startsWith('S:')) {
        return {'background-color': '#e8f1fb', 'font-style': 'italic'};
    }
    return null;
}
"""

# A replay robot's rank is its as-if place, in parentheses so it doesn't read as a real rank.
REPLAY_RANK_FORMATTER_JS = """
function(params) {
    if (params.value === null || params.value === undefined || params.value === '') return '';
    const replay = params.data && typeof params.data.Player_ID === 'string' && params.data.Player_ID.startsWith('S:');
    return replay ? '(' + params.value + ')' : String(params.value);
}
"""

# Rank sort: a replay robot's as-if rank r sits just above the real player ranked r. Missing ranks last.
REPLAY_RANK_COMPARATOR_JS = """
function(valueA, valueB, nodeA, nodeB, isDescending) {
    const replay = (n) => !!(n && n.data && typeof n.data.Player_ID === 'string' && n.data.Player_ID.startsWith('S:'));
    const num = (v) => (v === null || v === undefined || v === '') ? NaN : Number(v);
    let a = num(valueA), b = num(valueB);
    if (Number.isNaN(a) && Number.isNaN(b)) return 0;
    if (Number.isNaN(a)) return isDescending ? -1 : 1;
    if (Number.isNaN(b)) return isDescending ? 1 : -1;
    a -= replay(nodeA) ? 0.5 : 0;
    b -= replay(nodeB) ? 0.5 : 0;
    return a - b;
}
"""
