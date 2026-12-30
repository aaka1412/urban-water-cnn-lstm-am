import { Routes } from "@angular/router";
import { adminGuard, authGuard } from "./core";
import { Login, Shell } from "./shell";

export const dashRoutes: Routes = [
  { path: "login", component: Login },
  { path: "admin/login", component: Login },
  {
    path: "",
    component: Shell,
    canActivate: [authGuard],
    children: [
      { path: "", pathMatch: "full", redirectTo: "hydroshare" },
      {
        path: "hydroshare",
        loadComponent: () => import("./hydroshare").then((m) => m.HydroShare),
      },
      {
        path: "analytics",
        loadComponent: () => import("./hydroshare").then((m) => m.HydroShare),
      },
      {
        path: "predict",
        loadComponent: () => import("./hydroshare").then((m) => m.HydroShare),
      },
      {
        path: "models",
        loadComponent: () => import("./hydroshare").then((m) => m.HydroShare),
      },
      {
        path: "chatbot",
        loadComponent: () => import("./hydroshare").then((m) => m.HydroShare),
      },
      {
        path: "reports",
        loadComponent: () => import("./hydroshare").then((m) => m.HydroShare),
      },
      {
        path: "profile",
        loadComponent: () => import("./pages-user").then((m) => m.Profile),
      },
      {
        path: "admin",
        canActivate: [adminGuard],
        loadComponent: () => import("./pages-admin").then((m) => m.Admin),
      },
    ],
  },
  { path: "**", redirectTo: "" },
];
