import { createContext, useContext, useState, type ReactNode } from "react";

export type DatasetKey = "v3" | "v2";

type DatasetContextType = {
  dataset: DatasetKey;
  setDataset: (d: DatasetKey) => void;
};

const DatasetContext = createContext<DatasetContextType>({
  dataset: "v3",
  setDataset: () => {},
});

export function DatasetProvider({ children }: { children: ReactNode }) {
  const [dataset, setDataset] = useState<DatasetKey>("v3");
  return (
    <DatasetContext.Provider value={{ dataset, setDataset }}>
      {children}
    </DatasetContext.Provider>
  );
}

export function useDataset() {
  return useContext(DatasetContext);
}
