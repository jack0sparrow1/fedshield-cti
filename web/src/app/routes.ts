import { createBrowserRouter } from "react-router";
import { Root } from "./layouts/Root";
import { LandingPage } from "./pages/LandingPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { IRLPage } from "./pages/IRLPage";

export const router = createBrowserRouter([
  {
    path: "/",
    Component: Root,
    children: [
      { index: true, Component: LandingPage },
      { path: "experiments", Component: ExperimentsPage },
      { path: "irl", Component: IRLPage },
    ],
  },
]);
