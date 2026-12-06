import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App.jsx";

const initialSession = {
  session_id: "review-123",
  evidence_status: "known_symptom_evidence",
  known_feature_count: 1,
  feature_states: { fever: 1, cough: null },
  model_scope: { symptom_count: 47, condition_count: 36 },
  score_notice: "Scores order the model's matches; they are not percentages or a personal estimate of having a condition.",
  differential: [
    { disease: "Pneumonia", display_name: "Pneumonia", score: 0.42, definition: "A lung infection.", source_name: "MedlinePlus, U.S. National Library of Medicine", source_url: "https://medlineplus.gov/pneumonia.html" },
    { disease: "Common cold", display_name: "Common cold", score: 0.31, definition: "A viral infection of the upper airways.", source_name: "MedlinePlus, U.S. National Library of Medicine", source_url: "https://medlineplus.gov/commoncold.html" },
    { disease: "Sepsis", display_name: "Sepsis", score: 0.11, definition: "A serious response to infection.", source_name: "MedlinePlus, U.S. National Library of Medicine", source_url: "https://medlineplus.gov/sepsis.html" },
  ],
  explanation: "The model compared the symptom answers recorded here with examples it learned from and placed Pneumonia first. These are possible matches, not a diagnosis.",
  next_question: { feature: "cough", text: "Are you currently experiencing cough?" },
  questions_used: 0,
  question_limit: 3,
};

function jsonResponse(body, status = 200) {
  return Promise.resolve({
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(body),
  });
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

beforeEach(() => {
  vi.stubGlobal("scrollTo", vi.fn());
});

describe("V2 symptom review interface", () => {
  it("submits symptom text and displays the returned V2 review", async () => {
    const fetchMock = vi.fn(() => jsonResponse(initialSession, 201));
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);

    fireEvent.change(screen.getByLabelText("Describe what you have been experiencing"), { target: { value: "I have fever." } });
    fireEvent.click(screen.getByRole("button", { name: /review my symptoms/i }));

    expect(await screen.findByText("Your summary")).toBeInTheDocument();
    expect(screen.getByText("Pneumonia")).toBeInTheDocument();
    expect(screen.getByText("A lung infection.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Learn more about Pneumonia on MedlinePlus" })).toHaveAttribute(
      "href",
      "https://medlineplus.gov/pneumonia.html",
    );
    expect(screen.getByText(initialSession.explanation)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Are you currently experiencing cough?" })).toBeInTheDocument();
    expect(screen.getByText(/They are not a diagnosis/)).toBeInTheDocument();
    expect(screen.getByText("Model score 0.420")).toBeInTheDocument();
    expect(screen.getByText(/not percentages or a personal estimate/)).toBeInTheDocument();
    expect(screen.getByText("47", { selector: "strong" })).toBeInTheDocument();
    expect(screen.getByText("36", { selector: "strong" })).toBeInTheDocument();
    expect(screen.queryByText("0.42")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /show all 36/i })).toBeInTheDocument();
    expect(screen.queryByText("Heart failure")).not.toBeInTheDocument();
    expect(window.scrollTo).toHaveBeenCalledWith({ top: 0, behavior: "smooth" });
    expect(fetchMock).toHaveBeenCalledWith(
      "/v2/sessions",
      expect.objectContaining({ method: "POST", body: JSON.stringify({ text: "I have fever." }) }),
    );
  });

  it("loads the full set of condition definitions when requested", async () => {
    const allConditions = {
      ...initialSession,
      differential: [{
        disease: "Heart failure",
        display_name: "Heart failure",
        score: 0.075,
        definition: "The heart cannot pump enough blood to meet the body's needs.",
        source_name: "MedlinePlus",
        source_url: "https://medlineplus.gov/heartfailure.html",
      }],
    };
    const fetchMock = vi.fn()
      .mockImplementationOnce(() => jsonResponse(initialSession, 201))
      .mockImplementationOnce(() => jsonResponse(allConditions));
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /review my symptoms/i }));
    await screen.findByText("Your summary");
    fireEvent.click(screen.getByRole("button", { name: /show all 36/i }));

    expect(await screen.findByText("The heart cannot pump enough blood to meet the body's needs.")).toBeInTheDocument();
    expect(screen.getByText("Model score 0.075")).toBeInTheDocument();
    expect(fetchMock).toHaveBeenLastCalledWith(
      "/v2/sessions/review-123/predict",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("explains when no clear symptoms were identified", async () => {
    const emptyReview = { ...initialSession, evidence_status: "no_known_symptom_evidence" };
    vi.stubGlobal("fetch", vi.fn(() => jsonResponse(emptyReview, 201)));
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /review my symptoms/i }));

    expect(await screen.findByText(/This list is only a starting point/)).toBeInTheDocument();
  });

  it("sends an unsure answer and replaces the follow-up question", async () => {
    const afterUnsure = { ...initialSession, next_question: { feature: "fatigue", text: "Are you currently experiencing fatigue?" }, questions_used: 1 };
    const fetchMock = vi.fn().mockImplementationOnce(() => jsonResponse(initialSession, 201)).mockImplementationOnce(() => jsonResponse(afterUnsure));
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /review my symptoms/i }));
    await screen.findByText("Your summary");
    fireEvent.click(screen.getByRole("button", { name: /not sure/i }));

    expect(await screen.findByRole("heading", { name: "Are you currently experiencing fatigue?" })).toBeInTheDocument();
    expect(fetchMock).toHaveBeenLastCalledWith(
      "/v2/sessions/review-123/answers",
      expect.objectContaining({ method: "POST", body: JSON.stringify({ answer: "unsure" }) }),
    );
  });

  it("handles a network failure without leaving the landing screen", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new TypeError("Failed to fetch")),
    );
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /review my symptoms/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Failed to fetch");
    expect(
      screen.getByRole("heading", { name: "What have you been experiencing?" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /review my symptoms/i }),
    ).toBeEnabled();
    expect(
      screen.getByLabelText("Describe what you have been experiencing"),
    ).toBeInTheDocument();
  });

  it("shows an API error without leaving the landing screen", async () => {
    vi.stubGlobal("fetch", vi.fn(() => jsonResponse({ detail: { message: "API is unavailable." } }, 503)));
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /review my symptoms/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent("API is unavailable.");
    expect(screen.getByRole("heading", { name: "What have you been experiencing?" })).toBeInTheDocument();
  });

  it("deletes the saved session when starting a new review", async () => {
    const fetchMock = vi.fn()
      .mockImplementationOnce(() => jsonResponse(initialSession, 201))
      .mockImplementationOnce(() => Promise.resolve({
        ok: true,
        status: 204,
        json: () => Promise.reject(new SyntaxError("No content")),
      }));
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /review my symptoms/i }));
    await screen.findByText("Your summary");
    fireEvent.click(screen.getByRole("button", { name: /start a new review/i }));

    expect(await screen.findByRole("heading", { name: /what have you been experiencing/i })).toBeInTheDocument();
    expect(fetchMock).toHaveBeenLastCalledWith(
      "/v2/sessions/review-123",
      expect.objectContaining({ method: "DELETE" }),
    );
  });

  it("warns when starting over cannot delete the saved session", async () => {
    const fetchMock = vi.fn()
      .mockImplementationOnce(() => jsonResponse(initialSession, 201))
      .mockImplementationOnce(() => jsonResponse({ detail: { message: "API is unavailable." } }, 503));
    vi.stubGlobal("fetch", fetchMock);
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /review my symptoms/i }));
    await screen.findByText("Your summary");
    fireEvent.click(screen.getByRole("button", { name: /start a new review/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/saved session could not be deleted/i);
    expect(screen.getByRole("heading", { name: /what have you been experiencing/i })).toBeInTheDocument();
  });

  it("shows a loading state while the session request is pending", async () => {
    let finishRequest;
    vi.stubGlobal("fetch", vi.fn(() => new Promise((resolve) => { finishRequest = resolve; })));
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /review my symptoms/i }));
    expect(screen.getByRole("button", { name: "Preparing your review…" })).toBeDisabled();

    finishRequest({ ok: true, status: 201, json: () => Promise.resolve(initialSession) });
    await waitFor(() => expect(screen.getByText("Your summary")).toBeInTheDocument());
  });

});
