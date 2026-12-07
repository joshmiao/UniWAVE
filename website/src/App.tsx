import { useEffect } from "react";
import Hero from "./components/site/Hero";
import { FilmSection } from "./components/site/FilmSection";
import ParadigmSection from "./components/overview/ParadigmSection";
import MethodSection from "./components/method/MethodSection";
import ResultsSection, {
  WorldResultsSection,
} from "./components/results/ResultsSection";
import ExploreSection from "./components/explore/ExploreSection";
import RealWorldSection from "./components/real-world/RealWorldSection";
import Citation from "./components/site/Citation";
import Navigation from "./components/site/Navigation";
import Footer from "./components/site/Footer";
import { chapters } from "./data/navigation";

export default function App() {
  useEffect(() => {
    const id = window.location.hash.slice(1);
    if (!chapters.some(([chapter]) => chapter === id)) return;
    let active = true;
    void document.fonts.ready.then(() => {
      if (active)
        document
          .getElementById(id)
          ?.scrollIntoView({ block: "start", behavior: "instant" });
    });
    return () => {
      active = false;
    };
  }, []);
  return (
    <>
      <Navigation />
      <main id="main">
        <Hero />
        <FilmSection />
        <ParadigmSection />
        <MethodSection />
        <ResultsSection />
        <WorldResultsSection />
        <ExploreSection />
        <RealWorldSection />
        <Citation />
      </main>
      <Footer />
    </>
  );
}
