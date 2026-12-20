import type { ChatMessage } from "@/lib/engine";

export const STORAGE_KEY = "tiny-llm.chat.v1";

export interface Session {
  id: string;
  title: string;
  updatedAt: number;
  messages: ChatMessage[];
}

export interface StoredChatState {
  sessions: Session[];
  activeId: string | null;
}

const EMPTY_STATE: StoredChatState = { sessions: [], activeId: null };

export function createId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `id-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function currentTime(): number {
  return Date.now();
}

export function makeTitle(text: string): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return "New chat";
  return clean.length > 64 ? `${clean.slice(0, 63).trimEnd()}…` : clean;
}

export function sortSessions(sessions: Session[]): Session[] {
  return [...sessions].sort((a, b) => b.updatedAt - a.updatedAt);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function sanitizeMessages(raw: unknown): ChatMessage[] {
  if (!Array.isArray(raw)) return [];

  const messages: ChatMessage[] = [];

  for (const item of raw) {
    if (!isRecord(item)) continue;

    const role =
      item.role === "assistant" ? "assistant" : item.role === "user" ? "user" : null;
    if (!role) continue;

    const content = typeof item.content === "string" ? item.content : "";
    const rawStatus = item.status;

    if (role === "user") {
      if (!content.trim()) continue;
    } else if (rawStatus === "pending" || rawStatus === "streaming") {
      if (!content) continue;
    } else if (!content) {
      continue;
    }

    const status =
      role === "user"
        ? "complete"
        : rawStatus === "complete" || rawStatus === "stopped"
          ? rawStatus
          : "stopped";

    const id =
      typeof item.id === "string" && item.id
        ? item.id
        : `restored-${messages.length}-${Math.random().toString(36).slice(2, 8)}`;

    messages.push({ id, role, content, status });
  }

  return messages;
}

export function loadChatState(): StoredChatState {
  if (typeof window === "undefined") return EMPTY_STATE;

  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return EMPTY_STATE;

    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed) || !Array.isArray(parsed.sessions)) {
      return EMPTY_STATE;
    }

    const sessions: Session[] = [];
    const seenIds = new Set<string>();

    for (const rawSession of parsed.sessions) {
      if (!isRecord(rawSession)) continue;

      const messages = sanitizeMessages(rawSession.messages);
      if (messages.length === 0) continue;

      let id =
        typeof rawSession.id === "string" && rawSession.id
          ? rawSession.id
          : createId();
      if (seenIds.has(id)) id = createId();
      seenIds.add(id);

      const firstUser = messages.find((message) => message.role === "user");
      const title =
        typeof rawSession.title === "string" && rawSession.title.trim()
          ? rawSession.title.trim().slice(0, 80)
          : makeTitle(firstUser?.content ?? "New chat");

      const updatedAt =
        typeof rawSession.updatedAt === "number" &&
        Number.isFinite(rawSession.updatedAt)
          ? rawSession.updatedAt
          : 0;

      sessions.push({ id, title, updatedAt, messages });
    }

    const sorted = sortSessions(sessions);
    const rawActive =
      typeof parsed.activeId === "string" ? parsed.activeId : null;
    const activeId =
      rawActive && sorted.some((session) => session.id === rawActive)
        ? rawActive
        : null;

    return { sessions: sorted, activeId };
  } catch {
    return EMPTY_STATE;
  }
}

export function saveChatState(state: StoredChatState): void {
  if (typeof window === "undefined") return;

  try {
    const payload = {
      version: 1,
      activeId: state.activeId,
      sessions: state.sessions
        .map((session) => ({
          id: session.id,
          title: session.title,
          updatedAt: session.updatedAt,
          messages: session.messages.flatMap((message) => {
            if (!message.content) return [];
            const status =
              message.role === "user" || message.status === "complete"
                ? "complete"
                : "stopped";
            return [
              {
                id: message.id,
                role: message.role,
                content: message.content,
                status,
              },
            ];
          }),
        }))
        .filter((session) => session.messages.length > 0),
    };

    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch {
    return;
  }
}

let cachedState: StoredChatState | null = null;
const listeners = new Set<() => void>();
let storageListenerAttached = false;

function emitChange(): void {
  for (const listener of listeners) listener();
}

function handleStorageEvent(event: StorageEvent): void {
  if (event.key !== STORAGE_KEY && event.key !== null) return;
  cachedState = loadChatState();
  emitChange();
}

export function subscribeChatState(listener: () => void): () => void {
  listeners.add(listener);

  if (typeof window !== "undefined" && !storageListenerAttached) {
    window.addEventListener("storage", handleStorageEvent);
    storageListenerAttached = true;
  }

  return () => {
    listeners.delete(listener);
    if (listeners.size === 0 && storageListenerAttached && typeof window !== "undefined") {
      window.removeEventListener("storage", handleStorageEvent);
      storageListenerAttached = false;
    }
  };
}

export function getChatStateSnapshot(): StoredChatState {
  if (cachedState === null) {
    cachedState = loadChatState();
  }
  return cachedState;
}

export function getChatServerSnapshot(): StoredChatState {
  return EMPTY_STATE;
}

export function updateChatState(
  updater: (previous: StoredChatState) => StoredChatState,
): void {
  const previous = getChatStateSnapshot();
  const next = updater(previous);
  if (next === previous) return;
  cachedState = next;
  saveChatState(next);
  emitChange();
}
