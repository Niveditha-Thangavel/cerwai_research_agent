import os
from dotenv import load_dotenv
from crewai import Agent,Task,Crew,LLM
from crewai_tools import SerperDevTool

load_dotenv() 
search_tool = SerperDevTool()

llm = LLM(
    model="ollama/tinyllama",
    base_url="http://localhost:11434",
)

def create_research_agent(use_gpt):
    return Agent(
        role = "Research Specialist",
        goal = "Conduct in-depth research on assigned {topic}.",
        backstory = "You are an expert researcher skilled in gathering and synthesizing information from various sources.",
        verbose = True,
        allow_delegation = False,
        tools = [search_tool],
        llm = llm
    )


def create_research_task(agent, topic):
    return Task(
        description = f"Research the following topic and provide a comprehensive summary: {topic}",
        agent = agent,
        expected_output = "A detailed report summarizing key findings on the topic."
    )

def run_research(topic, use_gpt = True):
    agent = create_research_agent(use_gpt)
    task = create_research_task(agent,topic)
    crew = Crew(agents=[agent], tasks=[task])
    result = crew.kickoff()
    return result

if __name__ == "__main__":
    print("Welcome to the Reseach Agent")
    use_gpt = input("Use GPT-4o-turbo? (yes/no): ").strip().lower() == 'yes'
    topic = input("Enter the research topic: ").strip()

    result = run_research(topic, use_gpt)
    print("Research Result:\n", result)