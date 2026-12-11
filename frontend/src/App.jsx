
import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { askClinicalQuestion } from "./services/api";
import {
    Send,
    Activity,
    FileText,
    Plus,
    ShieldCheck
} from "lucide-react";

import "./App.css";

function App() {
    const [question, setQuestion] = useState("");
    const [messages, setMessages] = useState([]);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");

    async function handleSubmit(e) {
        e.preventDefault();

        const currentQuestion = question.trim();

        if (!currentQuestion || loading) return;

        setMessages(prev => [
            ...prev,
            {
                role: "user",
                content: currentQuestion
            }
        ]);

        setQuestion("");
        setLoading(true);
        setError("");

        try {
            const result = await askClinicalQuestion(currentQuestion);

            setMessages(prev => [
                ...prev,
                {
                    role: "assistant",
                    content: result.answer,
                    supported: result.supported,
                    sources: result.sources || []
                }
            ]);

        } catch (err) {
            setError(err.message);
        } finally {
            setLoading(false);
        }
    }

    function startNewChat() {
        setMessages([]);
        setError("");
        setQuestion("");
    }

    return (
        <div className="app-container">

            <aside className="sidebar">

                <div className="brand">
                    <Activity size={27} />
                    <span>ICMR Clinical AI</span>
                </div>

                <button
                    className="new-chat"
                    onClick={startNewChat}
                >
                    <Plus size={18} />
                    New conversation
                </button>

                <div className="sidebar-info">
                    <p>KNOWLEDGE SOURCES</p>

                    <div>
                        <FileText size={16} />
                        Diabetes Mellitus Type 2
                    </div>

                    <div>
                        <FileText size={16} />
                        Hypertension in Adults
                    </div>
                </div>

                <div className="sidebar-footer">
                    <ShieldCheck size={16} />
                    Evidence-grounded responses
                </div>

            </aside>


            <main className="main-content">

                <header className="topbar">
                    <div>
                        <h3>Clinical Knowledge Assistant</h3>
                        <span>ICMR Standard Treatment Workflows</span>
                    </div>

                    <div className="status">
                        <span className="status-dot"></span>
                        AI System
                    </div>
                </header>


                <section className="chat-area">

                    {messages.length === 0 && (
                        <div className="welcome">

                            <div className="welcome-icon">
                                <Activity size={34} />
                            </div>

                            <h1>Clinical Knowledge Assistant</h1>

                            <p>
                                Ask questions about the available
                                ICMR clinical treatment workflows.
                                Answers are grounded in retrieved
                                document evidence.
                            </p>

                            <div className="suggestions">

                                <button
                                    onClick={() =>
                                        setQuestion(
                                            "What are the diagnostic criteria for Type 2 Diabetes Mellitus?"
                                        )
                                    }
                                >
                                    Diabetes diagnostic criteria
                                </button>

                                <button
                                    onClick={() =>
                                        setQuestion(
                                            "How is hypertension classified in adults?"
                                        )
                                    }
                                >
                                    Hypertension classification
                                </button>

                            </div>

                        </div>
                    )}


                    <div className="messages">

                        {messages.map((message, index) => (

                            <div
                                key={index}
                                className={`message ${message.role}`}
                            >

                                <div className="message-content">

                                    {message.role === "assistant" && (
                                        <div className="answer-status">
                                            {message.supported
                                                ? "ICMR evidence retrieved"
                                                : "Insufficient supporting evidence"}
                                        </div>
                                    )}

                                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                        {message.content}
                                    </ReactMarkdown>

                                    {message.sources?.length > 0 && (

                                        <div className="sources">

                                            <h4>Source documents</h4>

                                            {message.sources.map(
                                                (source, sourceIndex) => (
                                                    <div
                                                        className="source-item"
                                                        key={sourceIndex}
                                                    >
                                                        <FileText size={15} />
                                                        {source}
                                                    </div>
                                                )
                                            )}

                                        </div>
                                    )}

                                </div>

                            </div>

                        ))}

                        {loading && (
                            <div className="loading">
                                <span></span>
                                Searching ICMR documents and generating answer...
                            </div>
                        )}

                        {error && (
                            <div className="error-message">
                                {error}
                            </div>
                        )}

                    </div>

                </section>


                <form
                    className="input-area"
                    onSubmit={handleSubmit}
                >

                    <div className="input-wrapper">

                        <textarea
                            value={question}
                            onChange={e => setQuestion(e.target.value)}
                            placeholder="Ask a question about ICMR guidelines..."
                            rows={2}
                            onKeyDown={e => {
                                if (
                                    e.key === "Enter" &&
                                    !e.shiftKey
                                ) {
                                    e.preventDefault();
                                    handleSubmit(e);
                                }
                            }}
                        />

                        <button
                            type="submit"
                            disabled={loading || !question.trim()}
                        >
                            <Send size={19} />
                        </button>

                    </div>

                    <p className="disclaimer">
                        Educational decision-support prototype.
                        Not a substitute for professional medical judgment.
                    </p>

                </form>

            </main>

        </div>
    );
}

export default App;
