"use client";

import {
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import {
  AlertIcon,
  ArrowUpIcon,
  CloseIcon,
  MenuIcon,
  PlusIcon,
  StopIcon,
  TrashIcon,
} from "@/components/icons";
import { ModelLoader } from "@/components/model-loader";
import {
  getEngineServerStatusSnapshot,
  getEngineStatusSnapshot,
  isAbortError,
  preloadEngine,
  streamReply,
  subscribeEngineStatus,
  type ChatMessage,
} from "@/lib/engine";
import {
  createId,
  currentTime,
  getChatServerSnapshot,
  getChatStateSnapshot,
  makeTitle,
  sortSessions,
  subscribeChatState,
  updateChatState,
  type Session,
} from "@/lib/sessions";

const MAX_TEXTAREA_HEIGHT = 160;
const NO_MESSAGES: ChatMessage[] = [];

function settleAssistantMessage(
  messages: ChatMessage[],
  assistantId: string,
): ChatMessage[] {
  const assistant = messages.find((message) => message.id === assistantId);
  if (!assistant) return messages;
  if (!assistant.content) {
    return messages.filter((message) => message.id !== assistantId);
  }
  return messages.map((message) =>
    message.id === assistantId ? { ...message, status: "stopped" } : message,
  );
}

function completeAssistantMessage(
  messages: ChatMessage[],
  assistantId: string,
): ChatMessage[] {
  return messages.flatMap((message) => {
    if (message.id !== assistantId) return [message];
    if (!message.content) return [];
    return [{ ...message, status: "complete" as const }];
  });
}

export function Chat() {
  const { sessions, activeId } = useSyncExternalStore(
    subscribeChatState,
    getChatStateSnapshot,
    getChatServerSnapshot,
  );
  const engineStatus = useSyncExternalStore(
    subscribeEngineStatus,
    getEngineStatusSnapshot,
    getEngineServerStatusSnapshot,
  );

  const [draft, setDraft] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const scrollRef = useRef<HTMLElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const menuButtonRef = useRef<HTMLButtonElement | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const busyRef = useRef(false);
  const runIdRef = useRef(0);
  const runInfoRef = useRef<{ sessionId: string; assistantId: string } | null>(
    null,
  );
  const lastSessionRef = useRef<string | null>(null);

  const activeSession = activeId
    ? (sessions.find((session) => session.id === activeId) ?? null)
    : null;
  const messages = activeSession?.messages ?? NO_MESSAGES;
  const isEngineReady = engineStatus.phase === "ready";
  const composerPlaceholder =
    engineStatus.phase === "error"
      ? "Model unavailable"
      : isEngineReady
        ? "Message…"
        : "Preparing the local model…";

  const focusComposer = () => {
    if (typeof window === "undefined") return;
    if (window.matchMedia("(pointer: fine)").matches) {
      textareaRef.current?.focus({ preventScroll: true });
    }
  };

  useEffect(() => {
    if (window.matchMedia("(pointer: fine)").matches) {
      textareaRef.current?.focus({ preventScroll: true });
    }
  }, []);

  useEffect(() => {
    void preloadEngine().catch(() => undefined);
  }, []);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;

    el.style.height = "auto";
    const nextHeight = Math.min(el.scrollHeight, MAX_TEXTAREA_HEIGHT);
    el.style.height = `${nextHeight}px`;
    el.style.overflowY = el.scrollHeight > MAX_TEXTAREA_HEIGHT ? "auto" : "hidden";
  }, [draft]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;

    const reduceMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    const sessionChanged = lastSessionRef.current !== activeId;
    lastSessionRef.current = activeId;

    el.scrollTo({
      top: el.scrollHeight,
      behavior: isStreaming || reduceMotion || sessionChanged ? "auto" : "smooth",
    });
  }, [activeId, messages, isStreaming]);

  useEffect(() => {
    if (!sidebarOpen) return;

    closeButtonRef.current?.focus();

    const handleKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") {
        setSidebarOpen(false);
        window.requestAnimationFrame(() => menuButtonRef.current?.focus());
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [sidebarOpen]);

  const closeSidebar = (restoreFocus = true) => {
    setSidebarOpen(false);
    if (restoreFocus) {
      window.requestAnimationFrame(() => menuButtonRef.current?.focus());
    }
  };

  const cancelActiveRun = () => {
    if (!busyRef.current) return;

    abortRef.current?.abort();
    const info = runInfoRef.current;

    runIdRef.current += 1;
    busyRef.current = false;
    abortRef.current = null;
    runInfoRef.current = null;
    setIsStreaming(false);

    if (info) {
      const finishedAt = currentTime();
      updateChatState((previous) => ({
        ...previous,
        sessions: sortSessions(
          previous.sessions.map((session) =>
            session.id === info.sessionId
              ? {
                  ...session,
                  updatedAt: finishedAt,
                  messages: settleAssistantMessage(
                    session.messages,
                    info.assistantId,
                  ),
                }
              : session,
          ),
        ),
      }));
    }
  };

  const sendMessage = async (rawText: string) => {
    const text = rawText.trim();
    if (
      !text ||
      busyRef.current ||
      getEngineStatusSnapshot().phase !== "ready"
    ) {
      return;
    }

    const now = currentTime();
    const targetSession = activeId
      ? (sessions.find((session) => session.id === activeId) ?? null)
      : null;
    const targetId = targetSession?.id ?? createId();
    const history = targetSession?.messages ?? NO_MESSAGES;

    const userMessage: ChatMessage = {
      id: createId(),
      role: "user",
      content: text,
      status: "complete",
    };
    const assistantId = createId();
    const assistantMessage: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      status: "pending",
    };
    const conversation = [...history, userMessage];

    if (targetSession) {
      updateChatState((previous) => ({
        ...previous,
        sessions: sortSessions(
          previous.sessions.map((session) =>
            session.id === targetId
              ? {
                  ...session,
                  updatedAt: now,
                  messages: [...session.messages, userMessage, assistantMessage],
                }
              : session,
          ),
        ),
      }));
    } else {
      const newSession: Session = {
        id: targetId,
        title: makeTitle(text),
        updatedAt: now,
        messages: [userMessage, assistantMessage],
      };
      updateChatState((previous) => ({
        sessions: [newSession, ...previous.sessions],
        activeId: targetId,
      }));
    }

    busyRef.current = true;
    runIdRef.current += 1;
    const runId = runIdRef.current;
    runInfoRef.current = { sessionId: targetId, assistantId };
    const controller = new AbortController();
    abortRef.current = controller;

    setIsStreaming(true);
    setError(null);
    setDraft("");
    setAnnouncement("Tiny is replying.");

    try {
      for await (const token of streamReply(conversation, {
        signal: controller.signal,
      })) {
        if (runIdRef.current !== runId) return;
        updateChatState((previous) => ({
          ...previous,
          sessions: previous.sessions.map((session) =>
            session.id === targetId
              ? {
                  ...session,
                  messages: session.messages.map((message) =>
                    message.id === assistantId
                      ? {
                          ...message,
                          content: message.content + token,
                          status: "streaming",
                        }
                      : message,
                  ),
                }
              : session,
          ),
        }));
      }

      if (runIdRef.current !== runId) return;
      const finishedAt = currentTime();
      updateChatState((previous) => ({
        ...previous,
        sessions: sortSessions(
          previous.sessions.map((session) =>
            session.id === targetId
              ? {
                  ...session,
                  updatedAt: finishedAt,
                  messages: completeAssistantMessage(
                    session.messages,
                    assistantId,
                  ),
                }
              : session,
          ),
        ),
      }));
      setAnnouncement("Tiny finished replying.");
    } catch (caught) {
      if (runIdRef.current !== runId) return;

      const finishedAt = currentTime();
      updateChatState((previous) => ({
        ...previous,
        sessions: sortSessions(
          previous.sessions.map((session) =>
            session.id === targetId
              ? {
                  ...session,
                  updatedAt: finishedAt,
                  messages: settleAssistantMessage(
                    session.messages,
                    assistantId,
                  ),
                }
              : session,
          ),
        ),
      }));

      if (isAbortError(caught) || controller.signal.aborted) {
        setAnnouncement("Reply stopped.");
      } else {
        console.error("[tiny] Reply failed:", caught);
        setError(
          caught instanceof Error && caught.message.length <= 120
            ? caught.message
            : "Something went wrong. Try again.",
        );
        setAnnouncement("Something went wrong.");
      }
    } finally {
      if (runIdRef.current === runId) {
        busyRef.current = false;
        abortRef.current = null;
        runInfoRef.current = null;
        setIsStreaming(false);
        focusComposer();
      }
    }
  };

  const stopGenerating = () => {
    abortRef.current?.abort();
  };

  const startNewChat = () => {
    closeSidebar(false);

    if (activeId === null && !busyRef.current) {
      focusComposer();
      return;
    }

    cancelActiveRun();
    updateChatState((previous) => ({ ...previous, activeId: null }));
    setDraft("");
    setError(null);
    setAnnouncement("New chat.");
    focusComposer();
  };

  const selectSession = (id: string) => {
    closeSidebar(false);

    if (id === activeId) {
      focusComposer();
      return;
    }

    cancelActiveRun();
    updateChatState((previous) => ({ ...previous, activeId: id }));
    setDraft("");
    setError(null);
    setAnnouncement("Conversation opened.");
    focusComposer();
  };

  const deleteSession = (id: string) => {
    if (!sessions.some((session) => session.id === id)) return;

    const isActive = id === activeId;
    if (isActive) cancelActiveRun();

    updateChatState((previous) => {
      const remaining = previous.sessions.filter(
        (session) => session.id !== id,
      );
      return {
        sessions: remaining,
        activeId: isActive ? (remaining[0]?.id ?? null) : previous.activeId,
      };
    });

    if (isActive) {
      setDraft("");
      setError(null);
      focusComposer();
    }

    setAnnouncement("Chat deleted.");
  };

  const retryModel = () => {
    void preloadEngine().catch(() => undefined);
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!isStreaming && isEngineReady) {
      void sendMessage(draft);
    }
  };

  const handleKeyDown = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    const composing = event.nativeEvent.isComposing || event.keyCode === 229;
    if (event.key === "Enter" && !event.shiftKey && !composing) {
      event.preventDefault();
      if (!isStreaming && isEngineReady) {
        void sendMessage(draft);
      }
    }
  };

  return (
    <div className="app">
      <div className="workspace">
        <button
          type="button"
          className={`sidebar-overlay${sidebarOpen ? " is-open" : ""}`}
          onClick={() => closeSidebar()}
          aria-label="Close sidebar"
          tabIndex={sidebarOpen ? 0 : -1}
        />

        <aside
          id="chat-sidebar"
          className={`sidebar${sidebarOpen ? " is-open" : ""}`}
          aria-label="Conversations"
        >
          <header className="sidebar-header">
            <span className="brand">Tiny LLM</span>
            <button
              ref={closeButtonRef}
              type="button"
              className="icon-button sidebar-close"
              onClick={() => closeSidebar()}
              aria-label="Close sidebar"
              title="Close sidebar"
            >
              <CloseIcon className="icon-button-glyph" />
            </button>
          </header>

          <button type="button" className="new-chat" onClick={startNewChat}>
            <PlusIcon className="new-chat-icon" />
            <span>New chat</span>
          </button>

          {sessions.length > 0 ? (
            <ul className="session-list" aria-label="Chat history">
              {sessions.map((session) => {
                const isActive = session.id === activeId;
                return (
                  <li
                    key={session.id}
                    className={`session-item${isActive ? " is-active" : ""}`}
                  >
                    <button
                      type="button"
                      className="session-select"
                      onClick={() => selectSession(session.id)}
                      aria-current={isActive ? "true" : undefined}
                      title={session.title}
                    >
                      <span className="session-title">{session.title}</span>
                    </button>
                    <button
                      type="button"
                      className="session-delete"
                      onClick={() => deleteSession(session.id)}
                      aria-label={`Delete chat: ${session.title}`}
                      title="Delete"
                    >
                      <TrashIcon className="session-delete-icon" />
                    </button>
                  </li>
                );
              })}
            </ul>
          ) : null}
        </aside>

        <div className="main" inert={sidebarOpen ? true : undefined}>
          <header className="mobile-topbar">
            <button
              ref={menuButtonRef}
              type="button"
              className="icon-button"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
              aria-controls="chat-sidebar"
              aria-expanded={sidebarOpen}
            >
              <MenuIcon className="icon-button-glyph" />
            </button>
            <span className="brand">Tiny LLM</span>
          </header>

          <main className="chat-scroll" ref={scrollRef}>
            {messages.length > 0 ? (
              <ol className="message-list" aria-label="Conversation">
                {messages.map((message) => (
                  <MessageItem key={message.id} message={message} />
                ))}
              </ol>
            ) : null}
            <ModelLoader status={engineStatus} onRetry={retryModel} />
          </main>

          <footer className="composer-area">
            {error ? (
              <div className="composer-error" role="alert">
                <AlertIcon className="composer-error-icon" />
                <span>{error}</span>
              </div>
            ) : null}

            <form className="composer" onSubmit={handleSubmit}>
              <div className="composer-card">
                <label className="sr-only" htmlFor="composer-input">
                  Message Tiny LLM
                </label>
                <textarea
                  id="composer-input"
                  ref={textareaRef}
                  className="composer-input"
                  rows={1}
                  value={draft}
                  onChange={(event) => setDraft(event.target.value)}
                  onKeyDown={handleKeyDown}
                  placeholder={composerPlaceholder}
                  autoComplete="off"
                  enterKeyHint="send"
                  spellCheck
                />

                <div className="composer-row">
                  <p className="composer-hint" aria-hidden="true">
                    <kbd>Enter</kbd>
                    <span>send</span>
                    <span className="hint-sep">·</span>
                    <kbd>Shift</kbd>
                    <span>+</span>
                    <kbd>Enter</kbd>
                    <span>new line</span>
                  </p>

                  {isStreaming ? (
                    <button
                      type="button"
                      className="send-button"
                      onClick={stopGenerating}
                      aria-label="Stop generating"
                      title="Stop"
                    >
                      <StopIcon className="send-icon" />
                    </button>
                  ) : (
                    <button
                      type="submit"
                      className="send-button"
                      disabled={!draft.trim() || !isEngineReady}
                      aria-label="Send message"
                      title="Send"
                    >
                      <ArrowUpIcon className="send-icon" />
                    </button>
                  )}
                </div>
              </div>
            </form>
          </footer>
        </div>
      </div>

      <div
        className="sr-only"
        role="status"
        aria-live="polite"
        aria-atomic="true"
      >
        {announcement}
      </div>
    </div>
  );
}

function MessageItem({ message }: { message: ChatMessage }) {
  const isAssistant = message.role === "assistant";
  const isPending = isAssistant && message.status === "pending";
  const isTyping = isAssistant && message.status === "streaming";

  return (
    <li
      className={`message ${
        isAssistant ? "message--assistant" : "message--user"
      }`}
    >
      {isPending ? (
        <div className="message-body message-body--pending">
          <span className="thinking-dots" aria-hidden="true">
            <span className="thinking-dot" />
            <span className="thinking-dot" />
            <span className="thinking-dot" />
          </span>
          <span className="sr-only">Tiny is thinking…</span>
        </div>
      ) : (
        <div className="message-body">
          {message.content}
          {isTyping ? <span className="stream-caret" aria-hidden="true" /> : null}
        </div>
      )}
    </li>
  );
}
