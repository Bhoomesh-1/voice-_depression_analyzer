class Solution {
    
    
    
    private void dfsRec(int Node, boolean[]visited, ArrayList<ArrayList<Integer>> adj, ArrayList<Integer> res){
        visited[Node]= true;
        res.add(Node);
        
    
    for(int neighbor : adj.get(Node)){
        if(!visited[neighbor]){
            dfsRec(neighbor, visited ,adj , res);
        }
    }
}
    // Function to return a list containing the DFS traversal of the graph.
    public ArrayList<Integer> dfs(ArrayList<ArrayList<Integer>> adj) {
        // Code here
        
        int V = adj.size();
        
        boolean visited [] = new boolean[V];
        
        ArrayList<Integer> res = new ArrayList<>();
        
        dfsRec(0, visited , adj , res);
        
        return res;
        
        
    }
}
